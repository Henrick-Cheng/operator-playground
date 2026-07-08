# 传统图像算子可视化 Playground

上传图像 → 侧栏勾选算子 → 调参数 → 点「处理」→ 左右对比原图/处理图 + 逐算子耗时。

## 运行

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

浏览器自动打开 `http://localhost:8501`。纯 CPU，无需 GPU。

## 目录

```
operator_playground/
├── app.py                 # Streamlit 主程序（框架 owner 维护，加算子不用改这里）
├── requirements.txt
├── operators/
│   ├── base.py            # ⭐ 共享接口 Param / Operator / REGISTRY（改这里双方都受影响）
│   ├── correction.py      # A组：暗场/平场/亮度归一化/去条纹
│   ├── denoise.py         # A组：Gaussian/Median/Bilateral/NLM
│   └── detection.py       # B组：检测/边缘/形态（含 Otsu 示例 + overlay 骨架）
└── README.md
```

## ⭐ 接口契约（两人必须一致，改动前先同步）

**数据契约（最重要）**：算子之间用「单通道灰度 `uint8`（0–255）」串联。
- `apply(img, **参数)` 收到的 `img` 是灰度 `uint8`，默认也**返回**灰度 `uint8`。
- **唯一例外**：ROI / overlay 类算子返回 **3 通道 BGR 彩色图**（要画彩色框），app 显示端会自动 `BGR→RGB`。
- 算子内部统一先调 `ensure_gray(img)` 兜底，避免收到彩色图时崩。

**文件归属**：`base.py` / `app.py` 由框架 owner（成江梓豪）维护，另一位不要改；B 组只在 `detection.py` 加算子。

## 怎么加一个算子（3 步，不碰 UI）

```python
from .base import Operator, Param, register, ensure_gray
import cv2

@register                                  # ← 3. 注册，app 自动生成勾选框+控件
class MyOp(Operator):
    id = "my_op"                           # 全局唯一
    name_cn = "我的算子"
    group = "检测"                          # 校正/去噪/检测/边缘/形态 → 决定分组与管线顺序
    params = [                             # ← 1. 声明参数（key 要和 apply 参数名一致）
        Param("thresh", "阈值", "int", default=128, lo=0, hi=255, step=1),
    ]
    def apply(self, img, thresh=128, **kw):  # ← 2. 实现算法
        g = ensure_gray(img)
        _, out = cv2.threshold(g, thresh, 255, cv2.THRESH_BINARY)
        return out                          # 灰度 uint8（overlay 类则返回 BGR 彩色）
```

`Param.kind` 支持：`int` / `float`（滑块）、`choice`（下拉）、`bool`（勾选框）、`image`（上传参考帧，如暗场/平场）。

## 分工

| 人 | 负责 |
|---|---|
| 成江梓豪 | app 骨架 + `base.py` 注册表 + **A 组**（校正/归一化/去噪） |
| 另一位 | **B 组**：自适应阈值 / 正负异常检出 / 形态学开闭 / Top-hat·Bottom-hat / Sobel·Scharr / Laplacian / Canny / DoG·LoG / 连通域分析 / ROI overlay（照 `detection.py` 里的 Otsu 示例加） |
