# 传统图像算子可视化 Playground

上传图像 → 侧栏用「下拉选算子 + ➕添加」搭建**处理流水线**（可 ↑↓ 排序、✕ 删除、同一算子多次使用）→ **调参实时刷新**右侧结果 → 左右对比原图/处理图 + 逐步耗时（含前缀缓存命中标记）。

> 算子的**先后顺序会影响结果**，故流水线顺序由用户显式编排（不再是固定的分组顺序）。慢算子（如 NLM 去噪）可关掉「⚡ 实时运行」改用「▶ 运行」按钮触发。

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
├── app.py                 # Streamlit 主程序（流水线编排器 + 实时刷新 + 前缀缓存，框架 owner 维护）
├── requirements.txt
├── operators/
│   ├── base.py            # ⭐ 共享接口 Param / Operator / REGISTRY + 返回值契约（unpack_result 等）
│   ├── correction.py      # A组：暗场/平场/亮度归一化/去条纹
│   ├── denoise.py         # A组：Gaussian/Median/Bilateral/NLM
│   └── detection.py       # B组：检测/边缘/形态（含 Otsu 示例 + overlay 骨架）
├── docs/
│   └── B组算子规格对齐清单.md  # 带教 3.1–3.14 规格 vs 现有算子的差距对照（交接 B 组）
├── tests/
│   └── smoke_test.py      # 冒烟测试（无 Streamlit 依赖）：全算子过 unpack + dict 契约 + 签名/缓存
└── README.md
```

冒烟测试：`python tests/smoke_test.py`（或 `python -m pytest tests/`）。

## ⭐ 接口契约（两人必须一致，改动前先同步）

**数据契约（最重要）**：算子之间用「单通道灰度 `uint8`（0–255）」串联。
- `apply(img, **参数)` 收到的 `img` 是灰度 `uint8`，默认也**返回**灰度 `uint8`。
- 算子内部统一先调 `ensure_gray(img)` 兜底，避免收到彩色图时崩。

**返回值契约**：`apply()` 支持两种返回，框架用 `unpack_result()`（`base.py`）统一解包：
- **ndarray**（旧写法，完全兼容）：灰度 `uint8`；**唯一例外** ROI/overlay 类返回 **3 通道 BGR 彩图**（app 自动 `BGR→RGB`）。
- **dict**（对齐带教 3.x 规格）：约定键 `mask` / `score_map` / `image`(或 `overlay`) / `debug_info` / 其余 ndarray / `list[dict]`。框架自动：
  - 选下游传图：`mask` > `image`/`overlay` > `score_map` > 首个 ndarray；`score_map`(float) 自动归一化显示；
  - 标量/字符串 → `debug_info`（逐步详情里 `st.json` 展示）；`list[dict]` → 表格；其余 ndarray（`gx`/`gy` 等）→ aux 图；
  - **dict 里的彩图按 RGB**（对齐 `draw_detections` 规格），与 ndarray 直返的 BGR 并存、互不干扰。

**文件归属**：`base.py` / `app.py` 由框架 owner（成江梓豪）维护，龚天昊不要改；B 组只在 `detection.py`（及可新建的 `detection_core.py`）加算子。详见 `docs/B组算子规格对齐清单.md`。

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

**返回 dict 的写法**（对齐 3.x 规格，框架自动解包）：

```python
    def apply(self, img, thresh=128, **kw):
        g = ensure_gray(img)
        t, mask = cv2.threshold(g, thresh, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)
        return {"mask": mask, "debug_info": {"otsu_threshold": t}}   # mask 传下游，阈值进 debug
```

`Param.kind` 支持：`int` / `float`（滑块）、`int_input` / `float_input`（带范围校验的数字框）、`choice`（下拉）、`bool`（勾选框）、`image`（上传参考帧，如暗场/平场）。可选 `show_when={"依赖参数": 期望值}` 做条件显示；跨参数校验覆盖 `validate(kwargs)`（返回警告文案或 `None`）。

## 分工

| 人 | 负责 |
|---|---|
| 成江梓豪 | app 骨架 + `base.py` 注册表 + **A 组**（校正/归一化/去噪） |
| 龚天昊 | **B 组**：自适应阈值 / 正负异常检出 / 形态学开闭 / Top-hat·Bottom-hat / Sobel·Scharr / Laplacian / Canny / DoG·LoG / 连通域分析 / ROI overlay（照 `detection.py` 里的 Otsu 示例加）；**对齐带教 3.1–3.14 规格见 `docs/B组算子规格对齐清单.md`** |
