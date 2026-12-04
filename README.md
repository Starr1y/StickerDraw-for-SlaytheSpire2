# StickerDraw for Slay the Spire 2

Windows 绘制工具，可以把图片、文字或模型生成的内容变成笔画，再用鼠标右键拖动画到指定区域。

![StickerDraw 的图片线稿预览和目标画布设置](docs/preview.png)

## 使用

1. 从 [GitHub Releases](https://github.com/Starr1y/StickerDraw-for-SlaytheSpire2/releases/latest) 下载 Windows 版并运行。
2. 点击 **选取画布**，切换到支持右键拖动画线的目标窗口。鼠标移到画布左上角按 **N**，再移到右下角按 **N**。
3. 在侧栏选择内容来源，准备笔画并检查预览。切回目标窗口按 **M** 绘制，或点击 **开始绘制** 并在 3 秒内切回目标窗口。按 **Esc** 可停止。

| 来源 | 用法 |
| --- | --- |
| 图片 | 打开 PNG、JPG、WebP、GIF 等图片并调整线稿细节。动图取首帧。 |
| 文字 | 输入中文、英文或数字，可换行。点击 **预览文字**，或选好画布后直接点击 **一键写出**。 |
| 提示词 | 填写 OpenAI 兼容的接口地址、模型名和所需的 API Key。选择 **图像生成接口** 或 **文本对话接口**，输入提示词后生成线稿。 |

模型接口地址可填 Base URL（例如 `https://api.openai.com/v1`），也可填完整的 `/images/generations` 或 `/chat/completions` 端点。本地服务若无需验证，API Key 可以留空。密钥仅在当前运行期间使用。

## 从源码运行

在 Windows 上使用 Python 3.10 或更新版本，并确保 Python 安装时启用了 Tcl/Tk。

```powershell
py -m pip install -r requirements.txt
py sticker_draw.py
```
