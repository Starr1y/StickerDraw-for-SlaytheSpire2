"""将图片、文字或模型生成的线稿，通过 Windows 鼠标右键画在指定区域。"""

import argparse
import base64
import binascii
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import json
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk
except ImportError as exc:
    raise SystemExit(
        '缺少图像处理依赖。请运行 py -m pip install Pillow opencv-python-headless'
    ) from exc


DETAILS = {
    '简洁': (2.4, 70, 145, 19, 1.35),
    '标准': (1.4, 40, 105, 9, 0.85),
    '精细': (0.9, 24, 72, 5, 0.55),
}
SPEEDS = {'慢速': 340, '正常': 650, '快速': 1040}
PREVIEW_SIZE = (728, 270)
UI = {
    'ground': '#e6e9ea',
    'sidebar': '#eef0f1',
    'card': '#fafbfa',
    'field': '#f1f3f2',
    'paper': '#f5f7f6',
    'dot': '#dce1de',
    'line': '#d6ddda',
    'ink': '#202623',
    'text': '#4b5851',
    'muted': '#65736b',
    'accent': '#d1e988',
}
UI_FONT = 'Microsoft YaHei UI'
SOURCE_NAMES = ('图片', '文字', '提示词')
VK_ESCAPE = 0x1B
VK_RBUTTON = 0x02
VK_N = 0x4E
VK_M = 0x4D
MODEL_TYPES = {
    '图像生成接口': ('images/generations', 'gpt-image-1'),
    '文本对话接口': ('chat/completions', 'gpt-4o-mini'),
}
MAX_API_BYTES = 32 * 1024 * 1024


def load_image(path):
    with Image.open(path) as source:
        animated = getattr(source, 'n_frames', 1) > 1
        frame = ImageOps.exif_transpose(source).convert('RGBA')
    return resize_frame(frame), animated


def resize_frame(frame):
    longest = max(frame.size)
    scale = min(480, max(320, longest)) / longest
    if scale != 1:
        resampling = Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC
        frame = frame.resize(
            tuple(max(1, round(side * scale)) for side in frame.size), resampling
        )
    return frame


def follow_edges(edges):
    """把单像素边缘分成可以连续绘制的线段和闭环。"""
    rows, columns = np.nonzero(edges)
    points = list(zip(columns.tolist(), rows.tolist()))
    present = set(points)
    neighbors = {}
    for x, y in points:
        adjacent = []
        for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1),
                       (1, 1), (-1, 1), (-1, -1), (1, -1)):
            candidate = (x + dx, y + dy)
            if candidate not in present:
                continue
            if dx and dy and ((x + dx, y) in present or (x, y + dy) in present):
                continue
            adjacent.append(candidate)
        neighbors[x, y] = adjacent

    visited = set()
    starts = [point for point in points if len(neighbors[point]) != 2] + points
    for start in starts:
        for next_point in neighbors[start]:
            previous = start
            path = [start]
            while (previous, next_point) not in visited:
                visited.add((previous, next_point))
                visited.add((next_point, previous))
                path.append(next_point)
                adjacent = neighbors[next_point]
                if next_point == start or len(adjacent) != 2:
                    break
                previous, next_point = next_point, (
                    adjacent[0] if adjacent[1] == previous else adjacent[1]
                )
            if len(path) > 1:
                yield path


def simplify_path(points, closed, minimum_length, tolerance):
    contour = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
    if len(contour) < 2 or cv2.arcLength(contour, closed) < minimum_length:
        return None
    simplified = cv2.approxPolyDP(contour, tolerance, closed).reshape(-1, 2)
    path = [tuple(point) for point in simplified.tolist()]
    if len(path) < 2:
        return None
    if closed and len(path) > 2:
        path.append(path[0])
    return path


def extract_strokes(frame, detail):
    sigma, low, high, minimum_length, tolerance = DETAILS[detail]
    alpha = np.asarray(frame.getchannel('A'))
    peak = int(alpha.max())
    if peak == 0:
        return []
    mask = ((alpha >= min(128, (peak + 1) // 2)) * 255).astype(np.uint8)
    transparent = bool(np.any(mask == 0))
    flattened = Image.alpha_composite(Image.new('RGBA', frame.size, 'white'), frame)
    colors = np.asarray(flattened.convert('RGB'))
    blurred = cv2.GaussianBlur(colors, (0, 0), sigma)
    edges = cv2.Canny(blurred, low, high, L2gradient=True)
    strokes = []
    if transparent:
        radius = math.ceil(2 * sigma)
        interior = cv2.erode(mask, np.ones((2 * radius + 1,) * 2, dtype=np.uint8))
        edges = cv2.bitwise_and(edges, interior)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            path = simplify_path(contour, True, minimum_length, tolerance)
            if path:
                strokes.append(path)
    for points in follow_edges(edges):
        closed = points[0] == points[-1]
        path = simplify_path(points[:-1] if closed else points, closed,
                             minimum_length, tolerance)
        if path:
            strokes.append(path)
    return strokes


def fit_strokes(strokes, box):
    left, top, right, bottom = box
    min_x = min(x for stroke in strokes for x, _ in stroke)
    max_x = max(x for stroke in strokes for x, _ in stroke)
    min_y = min(y for stroke in strokes for _, y in stroke)
    max_y = max(y for stroke in strokes for _, y in stroke)
    width, height = max_x - min_x, max_y - min_y
    scale = min((right - left) / max(width, 1), (bottom - top) / max(height, 1))
    start_x = (left + right - width * scale) / 2
    start_y = (top + bottom - height * scale) / 2
    return [[(round(start_x + (x - min_x) * scale),
              round(start_y + (y - min_y) * scale)) for x, y in stroke]
            for stroke in strokes]


def order_strokes(strokes):
    """每一笔从离上次抬笔位置最近的一端起笔。"""
    endpoints = np.asarray([(stroke[0], stroke[-1]) for stroke in strokes],
                           dtype=np.float64)
    available = np.ones(len(strokes), dtype=bool)
    position = np.asarray(min((end for stroke in strokes for end in (stroke[0], stroke[-1])),
                              key=lambda point: (point[1], point[0])))
    for _ in strokes:
        offsets = endpoints - position
        distances = np.einsum('ijk,ijk->ij', offsets, offsets)
        distances[~available] = np.inf
        index, reverse = divmod(int(distances.argmin()), 2)
        stroke = strokes[index]
        available[index] = False
        if reverse:
            stroke = stroke[::-1]
        position = stroke[-1]
        yield stroke


@lru_cache(maxsize=1)
def writing_font():
    fonts = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts'
    for name in ('msyh.ttc', 'simsun.ttc', 'msjh.ttc', 'segoeui.ttf'):
        try:
            return ImageFont.truetype(str(fonts / name), 72)
        except OSError:
            continue
    raise ValueError('找不到可用的 Windows 字体。')


def thin_text(mask):
    """把字形收细为单像素的中心线。"""
    pixels = mask.copy()
    while True:
        changed = False
        for odd in (False, True):
            center = pixels[1:-1, 1:-1]
            ring = (pixels[:-2, 1:-1], pixels[:-2, 2:], pixels[1:-1, 2:], pixels[2:, 2:],
                    pixels[2:, 1:-1], pixels[2:, :-2], pixels[1:-1, :-2], pixels[:-2, :-2])
            north, _, east, _, south, _, west, _ = ring
            count = ring[0].astype(np.uint8)
            transitions = np.zeros_like(count)
            for i, neighbor in enumerate(ring):
                transitions += (~neighbor & ring[(i + 1) % len(ring)])
                if i:
                    count += neighbor
            if odd:
                preserve = (north & east & west) | (north & south & west)
            else:
                preserve = (north & east & south) | (east & south & west)
            remove = center & (count >= 2) & (count <= 6) & (transitions == 1) & ~preserve
            if np.any(remove):
                center[remove] = False
                changed = True
        if not changed:
            return pixels


@lru_cache(maxsize=512)
def glyph_paths(character):
    font = writing_font()
    left, top, right, bottom = font.getbbox(character)
    pad = 2
    image = Image.new('L', (right - left + 2 * pad, bottom - top + 2 * pad))
    ImageDraw.Draw(image).text((pad - left, pad - top), character, font=font, fill=255)
    mask = np.asarray(image) >= 128
    paths = []
    for points in follow_edges(thin_text(mask)):
        closed = points[0] == points[-1]
        path = simplify_path(points[:-1] if closed else points, closed, 2.5, 0.75)
        if path:
            paths.append(path)

    # 笔画收细后可能只剩一个点，保留句点、冒号和字母上的点。
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    starts = [path[0] for path in paths]
    covered = {int(labels[y, x]) for x, y in starts}
    for index in range(1, count):
        if index in covered:
            continue
        x, y = map(round, centers[index])
        _, _, width, height, _ = stats[index]
        if width >= height:
            extent = max(1, int(width) // 5)
            paths.append([(x - extent, y), (x + extent, y)])
        else:
            extent = max(1, int(height) // 5)
            paths.append([(x, y - extent), (x, y + extent)])
    if paths:
        paths = list(order_strokes(paths))
    return tuple(tuple((x + left - pad, y + top - pad) for x, y in path) for path in paths)


def write_text_paths(value):
    content = value.replace('\r\n', '\n').replace('\r', '\n').expandtabs(4)
    lines = content.strip('\n').split('\n')
    if not content.strip():
        raise ValueError('请输入要写的文字。')
    if len(content) > 240 or len(lines) > 8:
        raise ValueError('一次最多写 240 个字符、8 行。')
    font = writing_font()
    paths = []
    line_height = sum(font.getmetrics()) + 8
    for row, line in enumerate(lines):
        x = 0.0
        for character in line:
            if not character.isspace():
                for glyph_path in glyph_paths(character):
                    paths.append([(round(x + px), row * line_height + py) for px, py in glyph_path])
            x += font.getlength(character) + 3
    if not paths:
        raise ValueError('这些文字没有可绘制的笔画。')
    return paths


@dataclass(frozen=True)
class ModelConfig:
    kind: str
    base_url: str
    model: str
    api_key: str

    def endpoint(self):
        suffix, _ = MODEL_TYPES[self.kind]
        url = self.base_url.strip().rstrip('/')
        parts = urlsplit(url)
        if (parts.scheme not in ('http', 'https') or not parts.hostname
                or parts.username is not None or parts.password is not None
                or parts.query or parts.fragment):
            raise ValueError('请输入有效的接口地址，例如 https://api.openai.com/v1。')
        if url.endswith('/' + suffix):
            return url
        return url + '/' + suffix


def read_api_response(request):
    try:
        with urlopen(request, timeout=90) as response:
            payload = response.read(MAX_API_BYTES + 1)
    except HTTPError as exc:
        with exc:
            summary = exc.read(8192)
        try:
            detail = json.loads(summary).get('error', {})
            if isinstance(detail, dict):
                detail = detail.get('message', '')
            detail = detail if isinstance(detail, str) else ''
        except (ValueError, AttributeError):
            detail = ''
        raise ValueError(f'接口返回 HTTP {exc.code}。{detail[:300]}') from exc
    except (TimeoutError, URLError) as exc:
        raise ValueError(f'连接模型接口失败。{exc}') from exc
    if len(payload) > MAX_API_BYTES:
        raise ValueError('模型回复超过 32 MB。')
    return payload


def parse_model_paths(content):
    if not isinstance(content, str):
        raise ValueError('模型没有返回线稿坐标。')
    content = content.strip()
    if content.startswith('```') and content.endswith('```') and '\n' in content:
        content = content.split('\n', 1)[1][:-3].strip()
    try:
        strokes = json.loads(content)['strokes']
        if not isinstance(strokes, list) or not strokes or len(strokes) > 600:
            raise ValueError
        result = []
        total = 0
        for stroke in strokes:
            if not isinstance(stroke, list) or len(stroke) < 2:
                raise ValueError
            total += len(stroke)
            if total > 12_000:
                raise ValueError
            path = []
            for point in stroke:
                if (not isinstance(point, list) or len(point) != 2
                        or any(type(value) not in (int, float) or not 0 <= value <= 1000
                               for value in point)):
                    raise ValueError
                xy = tuple(round(value) for value in point)
                if not path or path[-1] != xy:
                    path.append(xy)
            if len(path) >= 2:
                result.append(path)
        if not result:
            raise ValueError
    except (TypeError, KeyError, ValueError, RecursionError) as exc:
        raise ValueError('模型未返回有效的线稿坐标。可以简化提示词，或换用图像生成模型。') from exc
    return result


def generate_line_art(config, prompt):
    _, default_model = MODEL_TYPES[config.kind]
    payload = {'model': config.model.strip() or default_model}
    if config.kind == '图像生成接口':
        payload['prompt'] = (
            'Create a clean black outline drawing on a plain white background from the following '
            'description. Use simple connected outlines and clear black strokes. Avoid color, '
            'shading, textures, captions, and decorative borders.\n\n' + prompt
        )
        payload['n'] = 1
    else:
        payload['messages'] = [
            {'role': 'system', 'content': (
                'Draw a simple outline for the user using polylines. Return only JSON in the '
                'form {"strokes":[[[100,200],[400,250]],[[300,450],[500,450],[430,500]]]}. '
                'Each stroke is an ordered list of at least two [x,y] points. Coordinates '
                'are integers from 0 to 1000, origin at top left. Use about 5 to 30 strokes. '
                'Approximate curves with several points, repeat the starting point to close a '
                'shape, and leave the background blank. Include no text outside the JSON.'
            )},
            {'role': 'user', 'content': prompt},
        ]
        payload['stream'] = False

    request = Request(config.endpoint(), data=json.dumps(payload).encode('utf-8'),
                      headers={'Content-Type': 'application/json', 'Accept': 'application/json'})
    if config.api_key.strip():
        request.add_unredirected_header('Authorization', 'Bearer ' + config.api_key.strip())
    try:
        response = json.loads(read_api_response(request))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError('模型接口返回了无法识别的响应。') from exc

    if config.kind == '文本对话接口':
        try:
            content = response['choices'][0]['message']['content']
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError('接口回复中没有文本模型的输出。') from exc
        return parse_model_paths(content)

    try:
        item = response['data'][0]
        if item.get('b64_json'):
            data = base64.b64decode(item['b64_json'], validate=True)
        else:
            address = item['url']
            image_url = urlsplit(address)
            if (image_url.scheme not in ('http', 'https') or not image_url.hostname
                    or image_url.username is not None or image_url.password is not None):
                raise ValueError('图像链接无效。')
            data = read_api_response(Request(address))
    except (KeyError, IndexError, TypeError, AttributeError, binascii.Error) as exc:
        raise ValueError('图像生成接口没有返回可用的图片。') from exc
    try:
        frame, _ = load_image(BytesIO(data))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError('无法读取模型生成的图片。') from exc
    return frame


class MouseInput(ctypes.Structure):
    _fields_ = [
        ('dx', wintypes.LONG), ('dy', wintypes.LONG),
        ('mouseData', wintypes.DWORD), ('dwFlags', wintypes.DWORD),
        ('time', wintypes.DWORD), ('dwExtraInfo', ctypes.c_size_t),
    ]


class InputData(ctypes.Union):
    _fields_ = [('mouse', MouseInput)]


class Input(ctypes.Structure):
    _fields_ = [('type', wintypes.DWORD), ('data', InputData)]


class WindowsMouse:
    def __init__(self):
        self.user = ctypes.WinDLL('user32', use_last_error=True)
        signatures = {
            'GetCursorPos': ([ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
            'SetCursorPos': ([ctypes.c_int, ctypes.c_int], wintypes.BOOL),
            'GetAsyncKeyState': ([ctypes.c_int], ctypes.c_short),
            'WindowFromPoint': ([wintypes.POINT], wintypes.HWND),
            'GetAncestor': ([wintypes.HWND, wintypes.UINT], wintypes.HWND),
            'GetForegroundWindow': ([], wintypes.HWND),
            'SetForegroundWindow': ([wintypes.HWND], wintypes.BOOL),
            'SendInput': ([wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int], wintypes.UINT),
            'mouse_event': ([wintypes.DWORD] * 4 + [ctypes.c_size_t], None),
        }
        for name, (arguments, result) in signatures.items():
            method = getattr(self.user, name)
            method.argtypes = arguments
            method.restype = result

    def set_dpi_awareness(self):
        try:
            if self.user.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                return
        except AttributeError:
            pass
        try:
            if ctypes.WinDLL('shcore').SetProcessDpiAwareness(2) == 0:
                return
        except (AttributeError, OSError):
            pass
        self.user.SetProcessDPIAware()

    def cursor(self):
        point = wintypes.POINT()
        if not self.user.GetCursorPos(ctypes.byref(point)):
            raise ctypes.WinError(ctypes.get_last_error())
        return point.x, point.y

    def move(self, point):
        if not self.user.SetCursorPos(*point):
            raise ctypes.WinError(ctypes.get_last_error())

    def root_window(self, window):
        return (self.user.GetAncestor(window, 2) or window) if window else None

    def window_at(self, point):
        return self.root_window(self.user.WindowFromPoint(wintypes.POINT(*point)))

    def foreground(self):
        return self.root_window(self.user.GetForegroundWindow())

    def activate(self, window):
        return bool(self.user.SetForegroundWindow(window))

    def key_down(self, key):
        return bool(self.user.GetAsyncKeyState(key) & 0x8000)

    def right_button(self, held):
        flag = 0x0008 if held else 0x0010
        event = Input(0, InputData(MouseInput(0, 0, 0, flag, 0, 0)))
        if self.user.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) == 1:
            return
        if not held:
            self.user.mouse_event(flag, 0, 0, 0, 0)
            return
        raise RuntimeError('Windows 未接受鼠标输入。请检查目标软件的权限。')


class DrawingStopped(Exception):
    pass


@dataclass(frozen=True)
class CanvasArea:
    bounds: tuple[int, int, int, int]
    window: int


def draw_strokes(mouse, strokes, area, speed, stop, preserve_order=False):
    def check(point=None):
        if stop.is_set() or mouse.key_down(VK_ESCAPE):
            raise DrawingStopped('已停止绘制。')
        if mouse.foreground() != area.window:
            raise DrawingStopped('已停止绘制，请将选取画布时的窗口切到前台再启动。')
        if point is not None and mouse.window_at(point) != area.window:
            raise DrawingStopped('已停止绘制，目标坐标被其他窗口遮挡或画布已移动。')

    def wait(seconds):
        stop.wait(seconds)
        check()

    check()
    if mouse.key_down(VK_RBUTTON):
        raise DrawingStopped('请松开鼠标右键后再启动绘制。')
    left, top, right, bottom = area.bounds
    pad = max(2, min(24, round(0.045 * min(right - left, bottom - top))))
    mapped = fit_strokes(strokes, (left + pad, top + pad, right - pad, bottom - pad))
    number_drawn = 0
    drawing_order = mapped if preserve_order else order_strokes(mapped)
    for stroke in drawing_order:
        if all(point == stroke[0] for point in stroke):
            continue
        check(stroke[0])
        mouse.move(stroke[0])
        wait(0.025)
        if mouse.cursor() != stroke[0]:
            raise DrawingStopped('目标软件限制了鼠标位置，已停止绘制。')
        check(stroke[0])
        mouse.right_button(True)
        try:
            wait(0.015)
            for (x1, y1), (x2, y2) in zip(stroke, stroke[1:]):
                distance = math.hypot(x2 - x1, y2 - y1)
                if distance == 0:
                    continue
                steps = math.ceil(distance * 85 / speed)
                for step in range(1, steps + 1):
                    wait(distance / (speed * steps))
                    point = (round(x1 + (x2 - x1) * step / steps),
                             round(y1 + (y2 - y1) * step / steps))
                    check(point)
                    mouse.move(point)
            wait(0.016)
        finally:
            mouse.right_button(False)
        number_drawn += 1
    if not number_drawn:
        raise DrawingStopped('所选区域太小，无法画出线稿。')
    return f'绘制完成，共 {number_drawn} 笔。'


class Card(tk.Canvas):
    """圆角背景内嵌原生 Tk 控件，保留键盘焦点和缩放。"""

    def __init__(self, parent, fill, inset=16, radius=16):
        super().__init__(parent, bg=UI['ground'], borderwidth=0, highlightthickness=0,
                         width=1, height=1)
        self.fill = fill
        self.inset = inset
        self.radius = radius
        self.surface = self.create_image(0, 0, anchor='nw')
        self.body = tk.Frame(self, bg=fill)
        self.child = self.create_window(inset, inset, anchor='nw', window=self.body)
        self.photo = None
        self.bind('<Configure>', self.resize_surface)

    def resize_surface(self, event):
        width, height = event.width, event.height
        if min(width, height) <= 2 * self.inset:
            return
        image = Image.new('RGBA', (width * 2, height * 2))
        ImageDraw.Draw(image).rounded_rectangle(
            (0, 0, width * 2 - 1, height * 2 - 1), radius=self.radius * 2,
            fill=self.fill, outline=UI['line'], width=2,
        )
        self.photo = ImageTk.PhotoImage(image.resize((width, height), Image.Resampling.LANCZOS))
        self.itemconfigure(self.surface, image=self.photo)
        self.itemconfigure(self.child, width=width - 2 * self.inset,
                           height=height - 2 * self.inset)


def draw_icon(name, color, size=16):
    image = Image.new('RGBA', (64, 64))
    pen = ImageDraw.Draw(image)
    width = 5
    if name == 'image':
        pen.rounded_rectangle((6, 8, 58, 56), 8, outline=color, width=width)
        pen.ellipse((17, 18, 25, 26), fill=color)
        pen.line([(9, 46), (25, 31), (36, 42), (46, 32), (56, 42)],
                 fill=color, width=width, joint='curve')
    elif name == 'text':
        pen.line([(12, 19), (12, 12), (52, 12), (52, 19)], fill=color, width=width)
        pen.line([(32, 12), (32, 54)], fill=color, width=width)
        pen.line([(22, 54), (42, 54)], fill=color, width=width)
    elif name == 'prompt':
        pen.line([(12, 11), (52, 11), (57, 17), (57, 42), (51, 47), (25, 47),
                  (13, 55), (13, 47), (7, 42), (7, 17), (12, 11)],
                 fill=color, width=width, joint='curve')
        pen.line([(18, 25), (46, 25)], fill=color, width=width)
        pen.line([(18, 34), (37, 34)], fill=color, width=width)
    else:
        for line in (
            [(10, 25), (10, 11), (24, 11)], [(40, 11), (54, 11), (54, 25)],
            [(10, 39), (10, 53), (24, 53)], [(40, 53), (54, 53), (54, 39)],
            [(19, 39), (28, 30), (34, 35), (44, 24)],
        ):
            pen.line(line, fill=color, width=width, joint='curve')
    return image.resize((size, size), Image.Resampling.LANCZOS)


def configure_ui(root):
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('.', font=(UI_FONT, 10))
    root.option_add('*TCombobox*Listbox.background', UI['card'])
    root.option_add('*TCombobox*Listbox.foreground', UI['ink'])
    root.option_add('*TCombobox*Listbox.selectBackground', UI['accent'])
    root.option_add('*TCombobox*Listbox.selectForeground', UI['ink'])
    style.configure('TLabel', background=UI['card'], foreground=UI['ink'], font=(UI_FONT, 10))
    style.configure('TFrame', background=UI['card'])
    style.configure('TEntry', padding=(8, 4), fieldbackground=UI['field'],
                    bordercolor=UI['line'], lightcolor=UI['line'], darkcolor=UI['line'],
                    foreground=UI['ink'], insertcolor=UI['ink'])
    style.configure('TCombobox', padding=(8, 4), fieldbackground=UI['field'],
                    background=UI['field'], bordercolor=UI['line'],
                    lightcolor=UI['line'], darkcolor=UI['line'],
                    arrowcolor=UI['text'], foreground=UI['ink'])
    style.map('TEntry', bordercolor=[('focus', UI['muted'])])
    style.map('TCombobox', bordercolor=[('focus', UI['muted'])],
              fieldbackground=[('disabled', UI['card']), ('readonly', UI['field'])],
              foreground=[('disabled', UI['muted'])])
    style.layout('Content.TNotebook', [('Notebook.client', {'sticky': 'nswe'})])
    style.layout('Content.TNotebook.Tab', [])
    style.configure('Content.TNotebook', background=UI['card'], borderwidth=0, padding=0,
                    bordercolor=UI['card'], lightcolor=UI['card'], darkcolor=UI['card'])
    style.configure('Section.TLabel', font=(UI_FONT, 11, 'bold'))
    style.configure('Meta.TLabel', foreground=UI['muted'], font=(UI_FONT, 9))
    style.configure('Field.TLabel', foreground=UI['text'], font=(UI_FONT, 9))
    style.configure('Heading.TLabel', foreground=UI['ink'], background=UI['ground'],
                    font=(UI_FONT, 21, 'bold'))

    themes = {
        'Primary': (UI['ink'], '#363e38', '#101613', '#e7ebe8', UI['card'], UI['muted']),
        'Secondary': ('#eef1ef', '#e2e7e3', '#dbe2dc', '#f1f3f1', UI['ink'], UI['muted']),
        'Run': (UI['accent'], '#c8e077', '#bad36c', '#e7ebe8', UI['ink'], UI['muted']),
        'Nav': (UI['sidebar'], '#e1e7e3', '#d9e2dc', UI['sidebar'], UI['text'], UI['muted']),
        'Selected.Nav': (UI['card'], '#f4f7f4', '#e2e7e3', UI['card'], UI['ink'], UI['muted']),
    }
    images = []
    for theme, (normal, hover, pressed, disabled, foreground, muted) in themes.items():
        is_nav = 'Nav' in theme
        parent_color = UI['sidebar'] if is_nav else UI['card']
        backgrounds = []
        for fill, border in (
            (normal, None), (disabled, None), (pressed, None),
            (hover, None), (normal, '#75887b'),
        ):
            image = Image.new('RGB', (72, 72), parent_color)
            ImageDraw.Draw(image).rounded_rectangle((0, 0, 71, 71), 20, fill=fill,
                                                    outline=border, width=3)
            photo = ImageTk.PhotoImage(image.resize((24, 24), Image.Resampling.LANCZOS))
            backgrounds.append(photo)
        images.extend(backgrounds)
        surface = theme + '.StickerSurface'
        style.element_create(surface, 'image', backgrounds[0],
                             ('disabled', backgrounds[1]), ('pressed', backgrounds[2]),
                             ('focus', backgrounds[4]), ('active', backgrounds[3]),
                             border=8, sticky='nswe')
        name = theme + '.TButton'
        style.layout(name, [(surface, {'sticky': 'nswe', 'children': [
            ('Button.padding', {'sticky': 'nswe', 'children': [
                ('Button.label', {'sticky': 'nswe'}),
            ]}),
        ]})])
        style.configure(name, padding=(12, 5), foreground=foreground, background=parent_color,
                        font=(UI_FONT, 10), anchor='w' if is_nav else 'center')
        style.map(name, foreground=[('disabled', muted)])
    return images


class StickerApp:
    def __init__(self, root, mouse):
        self.root = root
        self.mouse = mouse
        self.frame = None
        self.strokes = []
        self.area = None
        self.selecting = False
        self.corner = None
        self.countdown = None
        self.worker = None
        self.stop = Event()
        self.results = SimpleQueue()
        self.generation_results = SimpleQueue()
        self.next_job = 0
        self.active_job = None
        self.ai_result = None
        self.ai_label = ''
        self.text_value = ''
        self.text_strokes = []
        self.closing = False
        self.keys = {key: mouse.key_down(key) for key in (VK_N, VK_M, VK_ESCAPE)}

        root.title('StickerDraw · 线稿绘制')
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.configure(bg=UI['ground'])
        width = min(1056, root.winfo_screenwidth() - 40)
        height = min(720, root.winfo_screenheight() - 80)
        root.geometry(f'{width}x{height}')
        root.minsize(min(width, 900), min(height, 630))
        self.theme_images = configure_ui(root)
        self.nav_icons = [ImageTk.PhotoImage(draw_icon(name, UI['ink']))
                          for name in ('image', 'text', 'prompt')]
        shell = tk.Frame(root, bg=UI['ground'])
        shell.pack(fill='both', expand=True, padx=12, pady=12)
        shell.columnconfigure(0, minsize=172)
        shell.columnconfigure(1, weight=1)
        shell.rowconfigure(0, weight=1)
        self.build_sidebar(shell)
        main = tk.Frame(shell, bg=UI['ground'])
        main.grid(row=0, column=1, sticky='nsew', padx=(16, 0))
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=1, minsize=196)
        ttk.Label(main, text='线稿预览', style='Heading.TLabel').grid(
            row=0, column=0, sticky='w', pady=(0, 12))

        preview_card = Card(main, UI['card'])
        preview_card.grid(row=1, column=0, sticky='nsew')
        preview_card.body.columnconfigure(0, weight=1)
        preview_card.body.rowconfigure(1, weight=1)
        toolbar = ttk.Frame(preview_card.body)
        toolbar.grid(row=0, column=0, sticky='ew', pady=(0, 12))
        toolbar.columnconfigure(0, weight=1)
        self.image_info = tk.StringVar()
        ttk.Label(toolbar, textvariable=self.image_info, style='Meta.TLabel', width=35).grid(
            row=0, column=0, sticky='w')
        self.detail = tk.StringVar(value='标准')
        self.detail_menu = ttk.Combobox(toolbar, textvariable=self.detail, values=list(DETAILS),
                                        state='readonly', width=5)
        self.detail_menu.grid(row=0, column=3, sticky='e')
        ttk.Label(toolbar, text='线稿细节', style='Field.TLabel').grid(
            row=0, column=2, sticky='e', padx=(0, 8))
        self.detail_menu.bind('<<ComboboxSelected>>', lambda _event: self.refresh())
        self.preview = tk.Canvas(preview_card.body, width=1, height=1, bg=UI['paper'],
                                 highlightthickness=0, borderwidth=0)
        self.preview.grid(row=1, column=0, sticky='nsew')
        self.photo = None
        self.preview_job = None
        self.preview.bind('<Configure>', self.schedule_preview)

        lower = tk.Frame(main, bg=UI['ground'])
        lower.grid(row=2, column=0, sticky='ew', pady=(12, 8))
        lower.columnconfigure(0, weight=1, minsize=388)
        lower.columnconfigure(1, minsize=262)
        lower.rowconfigure(0, minsize=232)
        source_card = Card(lower, UI['card'])
        source_card.grid(row=0, column=0, sticky='nsew', padx=(0, 12))
        self.build_sources(source_card.body)
        settings_card = Card(lower, UI['card'])
        settings_card.grid(row=0, column=1, sticky='nsew')
        self.build_settings(settings_card.body)

        footer = tk.Frame(main, bg=UI['ground'])
        footer.grid(row=3, column=0, sticky='ew')
        self.status = tk.StringVar()
        state_message = tk.Label(footer, textvariable=self.status, bg=UI['ground'],
                                 fg=UI['text'], font=(UI_FONT, 9), anchor='w',
                                 justify='left', wraplength=650)
        state_message.pack(side='left', fill='x', expand=True)
        footer.bind('<Configure>', lambda event: state_message.configure(
            wraplength=max(160, event.width - 16)))
        self.sources.bind('<<NotebookTabChanged>>', lambda _event: self.refresh())
        self.refresh()
        root.after(22, self.poll)

    def build_sidebar(self, shell):
        sidebar = Card(shell, UI['sidebar'], inset=12)
        sidebar.grid(row=0, column=0, sticky='nsew')
        panel = sidebar.body
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(6, weight=1)
        brand = tk.Frame(panel, bg=UI['sidebar'])
        brand.grid(row=0, column=0, sticky='ew', pady=(4, 24))
        tile = Image.new('RGBA', (72, 72))
        ImageDraw.Draw(tile).rounded_rectangle((0, 0, 71, 71), 18, fill=UI['ink'])
        tile.alpha_composite(draw_icon('mark', UI['accent'], 40), (16, 16))
        self.brand_image = ImageTk.PhotoImage(tile.resize((36, 36), Image.Resampling.LANCZOS))
        tk.Label(brand, image=self.brand_image, bg=UI['sidebar'], borderwidth=0).pack(side='left')
        tk.Label(brand, text='StickerDraw', fg=UI['ink'], bg=UI['sidebar'],
                 font=('Segoe UI', 12, 'bold')).pack(side='left', padx=(8, 0))
        self.nav_buttons = []
        self.nav_markers = []
        for index, (label, icon) in enumerate(zip(SOURCE_NAMES, self.nav_icons)):
            row = tk.Frame(panel, bg=UI['sidebar'])
            row.grid(row=index + 1, column=0, sticky='ew', pady=(0, 4))
            row.columnconfigure(1, weight=1)
            marker = tk.Frame(row, width=3, bg=UI['sidebar'])
            marker.grid(row=0, column=0, sticky='ns', pady=8, padx=(0, 3))
            button = ttk.Button(row, text=label, image=icon, compound='left',
                                style='Nav.TButton', command=lambda tab=index: self.sources.select(tab))
            button.grid(row=0, column=1, sticky='ew')
            self.nav_buttons.append(button)
            self.nav_markers.append(marker)
        shortcuts = tk.Frame(panel, bg=UI['sidebar'], highlightthickness=0)
        shortcuts.grid(row=7, column=0, sticky='ew', padx=4, pady=(0, 4))
        tk.Frame(shortcuts, bg=UI['line'], height=1).grid(
            row=0, column=0, columnspan=2, sticky='ew', pady=(0, 12))
        for index, (key, label) in enumerate((('N', '记录角点'), ('M', '开始绘制'), ('Esc', '停止')), 1):
            tk.Label(shortcuts, text=key, bg=UI['card'], fg=UI['ink'], width=4,
                     font=('Consolas', 10), pady=3).grid(row=index, column=0, sticky='w', pady=2)
            tk.Label(shortcuts, text=label, fg=UI['text'], bg=UI['sidebar'],
                     font=(UI_FONT, 9)).grid(row=index, column=1, sticky='w', padx=(8, 0))

    def build_settings(self, panel):
        panel.columnconfigure(0, weight=1)
        panel.columnconfigure(1, weight=1)
        ttk.Label(panel, text='目标画布', style='Section.TLabel').grid(
            row=0, column=0, columnspan=2, sticky='w', pady=(0, 8))
        self.area_info = tk.StringVar(value='画布未选取')
        ttk.Label(panel, textvariable=self.area_info, style='Meta.TLabel').grid(
            row=1, column=0, columnspan=2, sticky='w', pady=(0, 8))
        self.select_button = ttk.Button(panel, text='选取画布', command=self.select_area,
                                        style='Secondary.TButton')
        self.select_button.grid(row=2, column=0, columnspan=2, sticky='ew', pady=(0, 8))
        ttk.Label(panel, text='绘制速度', style='Field.TLabel').grid(row=3, column=0, sticky='w')
        self.speed = tk.StringVar(value='正常')
        self.speed_menu = ttk.Combobox(panel, textvariable=self.speed, values=list(SPEEDS),
                                       state='readonly', width=5)
        self.speed_menu.grid(row=3, column=1, sticky='e')
        self.start_button = ttk.Button(panel, text='开始绘制', command=self.arm_countdown,
                                       style='Run.TButton')
        self.start_button.grid(row=4, column=0, sticky='ew', padx=(0, 8), pady=(12, 0))
        self.stop_button = ttk.Button(panel, text='停止', command=self.cancel,
                                      style='Secondary.TButton')
        self.stop_button.grid(row=4, column=1, sticky='ew', pady=(12, 0))

    def build_sources(self, panel):
        self.sources = ttk.Notebook(panel, style='Content.TNotebook')
        self.sources.pack(fill='both', expand=True)
        image_tab = ttk.Frame(self.sources)
        text_tab = ttk.Frame(self.sources)
        model_tab = ttk.Frame(self.sources)
        for tab, label in zip((image_tab, text_tab, model_tab), SOURCE_NAMES):
            self.sources.add(tab, text=label)

        self.file_info = tk.StringVar()
        file_block = tk.Frame(image_tab, bg=UI['field'], highlightthickness=1,
                              highlightbackground=UI['line'])
        self.file_block = file_block
        tk.Label(file_block, image=self.nav_icons[0], bg=UI['field']).grid(
            row=0, column=0, rowspan=2, sticky='n', padx=(12, 8), pady=14)
        tk.Label(file_block, textvariable=self.file_info, bg=UI['field'], fg=UI['ink'],
                 font=(UI_FONT, 10), anchor='w', width=24).grid(
            row=0, column=1, sticky='ew', pady=12)
        file_block.columnconfigure(1, weight=1)
        self.choose_button = ttk.Button(image_tab, text='打开图片…', command=self.choose,
                                        style='Primary.TButton')
        self.choose_button.pack(anchor='w')

        self.text_input = self.text_field(text_tab, height=4)
        self.text_input.pack(fill='x', pady=(4, 8))
        self.text_input.bind('<<Modified>>', self.text_changed)
        text_actions = ttk.Frame(text_tab)
        text_actions.pack(fill='x')
        self.preview_text_button = ttk.Button(text_actions, text='预览文字', command=self.preview_text,
                                              style='Secondary.TButton')
        self.preview_text_button.pack(side='left')
        self.write_button = ttk.Button(text_actions, text='一键写出',
                                       command=self.write_text, style='Primary.TButton')
        self.write_button.pack(side='left', padx=(8, 0))

        model_tab.columnconfigure(1, weight=1)
        model_tab.columnconfigure(3, weight=1)
        self.model_kind = tk.StringVar(value=next(iter(MODEL_TYPES)))
        self.base_url = tk.StringVar(value='https://api.openai.com/v1')
        self.model_name = tk.StringVar(value=MODEL_TYPES[self.model_kind.get()][1])
        self.api_key = tk.StringVar()
        ttk.Label(model_tab, text='接口类型', style='Field.TLabel').grid(row=0, column=0, sticky='w')
        self.model_kind_input = ttk.Combobox(model_tab, textvariable=self.model_kind,
                                             values=list(MODEL_TYPES), state='readonly', width=10)
        self.model_kind_input.grid(row=0, column=1, sticky='ew', padx=(8, 12))
        self.model_kind_input.bind('<<ComboboxSelected>>', self.model_kind_changed)
        ttk.Label(model_tab, text='模型名', style='Field.TLabel').grid(row=0, column=2, sticky='w')
        self.model_name_input = ttk.Entry(model_tab, textvariable=self.model_name, width=10)
        self.model_name_input.grid(row=0, column=3, sticky='ew', padx=(8, 0))
        ttk.Label(model_tab, text='接口地址', style='Field.TLabel').grid(
            row=1, column=0, sticky='w', pady=4)
        self.base_url_input = ttk.Entry(model_tab, textvariable=self.base_url, width=12)
        self.base_url_input.grid(row=1, column=1, sticky='ew', padx=(8, 12), pady=4)
        ttk.Label(model_tab, text='API Key', style='Field.TLabel').grid(
            row=1, column=2, sticky='w', pady=4)
        self.api_key_input = ttk.Entry(model_tab, textvariable=self.api_key, show='*', width=10)
        self.api_key_input.grid(row=1, column=3, sticky='ew', padx=(8, 0), pady=4)
        ttk.Label(model_tab, text='提示词', style='Field.TLabel').grid(
            row=2, column=0, sticky='nw', pady=(4, 0))
        self.prompt_input = self.text_field(model_tab, height=2)
        self.prompt_input.grid(row=2, column=1, columnspan=3, sticky='ew', padx=(8, 0), pady=(0, 8))
        self.generate_button = ttk.Button(model_tab, text='生成线稿', command=self.start_generation,
                                          style='Primary.TButton')
        self.generate_button.grid(row=3, column=1, sticky='w')
        ttk.Label(model_tab, text='本地接口可留空 API Key', style='Meta.TLabel').grid(
            row=3, column=2, columnspan=2, sticky='e')

    def text_field(self, parent, height):
        return tk.Text(parent, height=height, width=16, wrap='word', undo=True, borderwidth=0,
                       font=(UI_FONT, 10), bg=UI['field'], fg=UI['ink'], padx=8, pady=6,
                       highlightthickness=1, highlightbackground=UI['line'],
                       highlightcolor=UI['muted'], selectbackground=UI['accent'],
                       selectforeground=UI['ink'], insertbackground=UI['ink'])

    def update_controls(self):
        generating = self.active_job is not None
        busy = self.worker is not None or self.countdown is not None or self.selecting or generating
        mode = self.sources.index('current')
        for index, button in enumerate(self.nav_buttons):
            active = index == mode
            state = 'disabled' if busy and not active else 'normal'
            self.sources.tab(index, state=state)
            button.configure(state=state, style='Selected.Nav.TButton' if active else 'Nav.TButton')
            self.nav_markers[index].configure(bg=UI['accent'] if active else UI['sidebar'])
        editable = 'disabled' if busy else 'normal'
        detail_allowed = mode == 0 or (mode == 2 and isinstance(self.ai_result, Image.Image))
        self.choose_button.configure(state='disabled' if busy else 'normal')
        self.select_button.configure(state='disabled' if busy else 'normal')
        self.detail_menu.configure(state='readonly' if not busy and detail_allowed else 'disabled')
        self.speed_menu.configure(state='disabled' if busy else 'readonly')
        for control in (self.text_input, self.preview_text_button, self.write_button,
                        self.model_name_input, self.base_url_input, self.api_key_input,
                        self.prompt_input, self.generate_button):
            control.configure(state=editable)
        self.model_kind_input.configure(state='disabled' if busy else 'readonly')
        self.start_button.configure(state='normal' if self.strokes and self.area and not busy
                                    else 'disabled')
        self.stop_button.configure(state='normal' if busy else 'disabled')

    def choose(self):
        path = filedialog.askopenfilename(
            title='选择表情包',
            filetypes=[('常见图片', '*.png *.jpg *.jpeg *.webp *.gif *.bmp *.tif *.tiff'),
                       ('所有文件', '*.*')],
        )
        if path:
            self.open_image(path)

    def open_image(self, path):
        try:
            frame, animated = load_image(path)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            messagebox.showerror('无法打开图片', str(exc), parent=self.root)
            return
        self.frame = frame
        self.file_info.set(Path(path).name + (' · 首帧' if animated else ''))
        self.file_block.pack(fill='x', pady=(4, 12), before=self.choose_button)
        self.refresh()

    def refresh(self):
        mode = self.sources.index('current')
        if mode == 0 and self.frame is not None:
            self.display_strokes(extract_strokes(self.frame, self.detail.get()))
        elif mode == 0:
            self.display_strokes([], empty='')
        elif mode == 1:
            self.display_strokes(self.text_strokes, empty='')
        elif self.ai_result is None:
            self.display_strokes([], empty='')
        else:
            paths = (extract_strokes(self.ai_result, self.detail.get())
                     if isinstance(self.ai_result, Image.Image) else self.ai_result)
            self.display_strokes(paths, self.ai_label)

    def display_strokes(self, paths, label='', empty='未找到可绘制的轮廓。'):
        self.strokes = paths
        preview = [part for part in (label, f'{len(paths)} 笔' if paths else '') if part]
        self.image_info.set(' · '.join(preview))
        self.status.set('' if paths else empty)
        self.paint_preview()
        self.update_controls()

    def schedule_preview(self, _event):
        if self.preview_job is None:
            self.preview_job = self.preview.after_idle(self.redraw_preview)

    def redraw_preview(self):
        self.preview_job = None
        self.paint_preview()

    def paint_preview(self):
        self.preview.delete('all')
        width, height = self.preview.winfo_width(), self.preview.winfo_height()
        if min(width, height) < 52:
            width, height = PREVIEW_SIZE
        size = (2 * width, 2 * height)
        image = Image.new('RGB', size, UI['card'])
        ink = ImageDraw.Draw(image)
        ink.rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), 20,
                              fill=UI['paper'], outline=UI['line'], width=2)
        dots = [(x, y) for x in range(36, size[0] - 32, 32) for y in range(36, size[1] - 32, 32)]
        for x, y in dots:
            ink.ellipse((x - 1, y - 1, x + 2, y + 2), fill=UI['dot'])
        for x, dx in ((28, 1), (size[0] - 29, -1)):
            for y, dy in ((28, 1), (size[1] - 29, -1)):
                ink.line([(x + 18 * dx, y), (x, y), (x, y + 18 * dy)],
                         fill='#a3b0a7', width=2)
        if self.strokes:
            bounds = (48, 38, size[0] - 48, size[1] - 38)
            for stroke in fit_strokes(self.strokes, bounds):
                ink.line(stroke, fill=UI['ink'], width=4, joint='curve')
        else:
            icon = draw_icon('mark', UI['muted'], 60)
            image.paste(icon, (width - 30, height - 30), icon)
        self.photo = ImageTk.PhotoImage(image.resize((width, height), Image.Resampling.LANCZOS))
        self.preview.create_image(0, 0, image=self.photo, anchor='nw')

    def text_changed(self, _event):
        if not self.text_input.edit_modified():
            return
        self.text_input.edit_modified(False)
        if self.text_strokes and self.text_input.get('1.0', 'end-1c') != self.text_value:
            self.text_strokes = []
            if self.sources.index('current') == 1:
                self.refresh()

    def preview_text(self):
        value = self.text_input.get('1.0', 'end-1c')
        try:
            if value != self.text_value or not self.text_strokes:
                self.text_strokes = write_text_paths(value)
                self.text_value = value
        except ValueError as exc:
            self.display_strokes([], empty=str(exc))
            return False
        self.refresh()
        return True

    def write_text(self):
        if not self.preview_text():
            return
        if self.area:
            self.arm_countdown(focus_target=True)
        else:
            self.select_area()

    def model_kind_changed(self, _event):
        defaults = {default for _, default in MODEL_TYPES.values()}
        if not self.model_name.get().strip() or self.model_name.get() in defaults:
            self.model_name.set(MODEL_TYPES[self.model_kind.get()][1])

    def start_generation(self):
        prompt = self.prompt_input.get('1.0', 'end-1c').strip()
        if not prompt or len(prompt) > 4000:
            self.status.set('请输入 1 到 4000 个字符的提示词。')
            return
        config = ModelConfig(self.model_kind.get(), self.base_url.get(),
                             self.model_name.get(), self.api_key.get())
        try:
            config.endpoint()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.next_job += 1
        job = self.next_job
        self.active_job = job
        self.ai_result = None
        self.display_strokes([], empty='正在等待模型生成线稿…')
        description = ' '.join(prompt.split())
        label = '模型生成 · ' + description[:48] + ('…' if len(description) > 48 else '')

        def run():
            try:
                art = generate_line_art(config, prompt)
            except Exception as exc:
                error = str(exc)
                if config.api_key.strip():
                    error = error.replace(config.api_key.strip(), '***')
                self.generation_results.put((job, label, None, error))
            else:
                self.generation_results.put((job, label, art, None))

        Thread(target=run, name='sticker-generation', daemon=True).start()

    def poll_generation(self):
        while True:
            try:
                job, label, art, error = self.generation_results.get_nowait()
            except Empty:
                return
            if job != self.active_job:
                continue
            self.active_job = None
            if error is not None:
                self.display_strokes([], empty=f'生成失败。{error}')
            else:
                self.ai_result = art
                self.ai_label = label
                self.refresh()

    def select_area(self):
        self.area = None
        self.corner = None
        self.selecting = True
        self.area_info.set('画布未选取')
        self.status.set('切换到目标画布，把鼠标移到左上角，然后按 N。')
        self.update_controls()

    def capture_corner(self):
        point = self.mouse.cursor()
        window = self.mouse.window_at(point)
        own_window = self.mouse.root_window(self.root.winfo_id())
        if not window or window == own_window or window != self.mouse.foreground():
            self.status.set('请把目标画布切到前台，再将鼠标移到画布内按 N。')
            return
        if self.corner is None:
            self.corner = point, window
            self.status.set('左上角已记录。把鼠标移到右下角，再按一次 N。')
        else:
            (left, top), first_window = self.corner
            right, bottom = point
            if first_window != window or right - left < 24 or bottom - top < 24:
                self.status.set('请在同一窗口选取右下角，区域最小为 24 × 24 像素。')
                return
            self.area = CanvasArea((left, top, right, bottom), window)
            self.selecting = False
            self.area_info.set(f'画布 {right - left + 1} × {bottom - top + 1} 像素')
            self.status.set('画布已选取。保持目标窗口在前台，按 M 开始。')
            self.update_controls()
        self.root.bell()

    def arm_countdown(self, focus_target=False):
        self.countdown = self.root.after(3000, self.begin)
        self.update_controls()
        focused = focus_target and (self.mouse.foreground() == self.area.window
                                    or self.mouse.activate(self.area.window))
        self.status.set('3 秒后开始写字。按 Esc 可取消。' if focused else
                        '3 秒后开始，请切回选好的目标窗口。')

    def begin(self):
        if self.countdown is not None:
            self.root.after_cancel(self.countdown)
            self.countdown = None
        if (self.selecting or self.worker is not None or self.active_job is not None
                or not self.strokes or not self.area):
            return
        if self.mouse.foreground() != self.area.window:
            self.status.set('请切回选取画布时的窗口，再按 M。')
            self.update_controls()
            return
        strokes, area, speed = self.strokes, self.area, SPEEDS[self.speed.get()]
        preserve_order = self.sources.index('current') == 1
        self.stop.clear()

        def run():
            try:
                result = draw_strokes(self.mouse, strokes, area, speed, self.stop, preserve_order)
            except DrawingStopped as exc:
                result = str(exc)
            except Exception as exc:
                result = f'绘制中断：{exc}'
            self.results.put(result)

        self.worker = Thread(target=run, name='sticker-drawing')
        self.worker.start()
        self.status.set('正在用鼠标右键绘制。按 Esc 可停止。')
        self.update_controls()

    def cancel(self):
        if self.worker is not None:
            self.stop.set()
        elif self.active_job is not None:
            self.active_job = None
            self.display_strokes([], empty='已取消等待模型结果。')
        elif self.countdown is not None:
            self.root.after_cancel(self.countdown)
            self.countdown = None
            self.status.set('已取消启动。')
        elif self.selecting:
            self.selecting = False
            self.corner = None
            self.status.set('已取消画布选取。')
        self.update_controls()

    def poll(self):
        self.poll_generation()
        if self.worker is not None:
            try:
                result = self.results.get_nowait()
            except Empty:
                pass
            else:
                self.worker.join()
                self.worker = None
                if self.closing:
                    self.root.destroy()
                    return
                self.status.set(result)
                self.update_controls()
        for key, was_down in self.keys.items():
            down = self.mouse.key_down(key)
            self.keys[key] = down
            if not down or was_down or self.closing:
                continue
            if key == VK_ESCAPE:
                self.cancel()
            elif key == VK_N and self.selecting:
                self.capture_corner()
            elif (key == VK_M and self.countdown is None
                  and self.mouse.foreground() != self.mouse.root_window(self.root.winfo_id())):
                self.begin()
        self.root.after(22, self.poll)

    def close(self):
        self.closing = True
        self.cancel()
        if self.worker is None:
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', nargs='?', help='要打开的表情包路径')
    args = parser.parse_args()
    if os.name != 'nt':
        parser.exit(1, '此脚本的鼠标控制需要 Windows。\n')
    mouse = WindowsMouse()
    mouse.set_dpi_awareness()
    root = tk.Tk()
    app = StickerApp(root, mouse)
    if args.image:
        app.open_image(args.image)
    root.mainloop()


if __name__ == '__main__':
    main()
