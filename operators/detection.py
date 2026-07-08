"""B 组 · 检测 / 边缘 / 形态算子 —— 由另一位实习生填充。

======================== 加算子只需 3 步 ========================
1) 写一个继承 Operator 的类，覆盖 id / name_cn / group / params。
2) 实现 apply(self, img, **参数)：
   - img 收到的是单通道灰度 uint8(0-255)，默认也返回单通道灰度 uint8；
   - 唯一例外：ROI/overlay 类算子返回 3 通道 BGR 彩色图（app 自动转 RGB 显示）。
3) 在类上方加 @register。app 会自动生成勾选框和参数控件，你不用碰 UI。
* params 里每个 Param.key 必须与 apply 的关键字参数名字一致；id 全局唯一。
* group 建议用 "检测" / "边缘" / "形态"（决定侧栏分组与管线顺序）。
=================================================================

下面 OtsuThreshold 是一个可运行示例（灰度返回），照它加即可。
文件末尾另有一个「彩色返回」的骨架示例，演示 overlay 类算子怎么写。
"""
import cv2
import numpy as np

from .base import Operator, Param, register, ensure_gray


@register
class OtsuThreshold(Operator):
    id = "otsu"
    name_cn = "二值化 (Otsu)"
    group = "检测"
    params = [
        Param("invert", "反相（暗缺陷取白）", "bool", default=False),
    ]

    def apply(self, img, invert=False, **kw):
        g = ensure_gray(img)
        flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        _, out = cv2.threshold(g, 0, 255, flag + cv2.THRESH_OTSU)
        return out


# ============ 待另一位实习生补齐（照上例）============
#   自适应阈值 / 正负异常检出 / 形态学开闭 / Top-hat·Bottom-hat /
#   Sobel·Scharr / Laplacian / Canny / DoG·LoG / 连通域分析 / ROI overlay
#
# ----- 【彩色返回骨架】ROI/overlay 类算子（返回 3 通道 BGR）-----
# @register
# class RoiOverlay(Operator):
#     id = "roi_overlay"; name_cn = "ROI overlay"; group = "形态"
#     params = [Param("thresh", "阈值", "int", default=128, lo=0, hi=255, step=1)]
#     def apply(self, img, thresh=128, **kw):
#         g = ensure_gray(img)
#         vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)      # 灰度转 3 通道底图
#         _, mask = cv2.threshold(g, thresh, 255, cv2.THRESH_BINARY)
#         n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
#         for i in range(1, n):
#             x, y, w, h, area = stats[i]
#             cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)  # BGR 红框
#         return vis                                      # 返回 BGR，app 自动转 RGB
