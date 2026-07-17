# B 组算子规格对齐清单（带教 3.1–3.14 vs 现有实现）

> **读者：龚天昊（B 组）。** 本文档只做「差距对照 + 改法建议」，**不含代码改动**——配套的框架层改造（`base.py` dict 返回契约、`app.py` 流水线编排器 + 实时刷新）已由框架 owner 完成并合入。你按本清单在 `detection.py` / 新建 `detection_core.py` 里对齐即可。

## 一、为什么有这份清单

带教给了一份 3.1–3.14 的算子函数规格，要求：
1. **纯函数签名**（如 `global_threshold(image, threshold, mode) -> dict`），返回 `dict`（含 `score_map` / `mask` / `debug_info` 等）；
2. `threshold=None` 时只出 `score_map`、不强制二值化；
3. 连通域要返回**每个区域的结构化统计**（`list[dict]`），可视化单独一层（`draw_detections`）。

我们现有 B 组算子是「`apply(img) -> ndarray`」的直返图，功能覆盖了大半，但**返回结构、部分模式、部分统计输出**与规格有差距。本清单逐条列出。

## 二、契约变化速览（对算子作者几乎零影响）

框架层已扩展 `apply()` 的返回值契约，**两种返回都支持**：

- **ndarray（旧写法，完全兼容）**：现有 16 个算子一行不用改也能继续跑。
- **dict（新写法，对齐规格）**：直接 `return {"mask": m, "score_map": s, "debug_info": {...}, "components": [...]}`，框架的 `unpack_result()`（在 `operators/base.py`）会自动：
  - 选下游传图：优先级 `mask` > `image`/`overlay` > `score_map` > 首个 ndarray；
  - `score_map`（float）自动 min-max 归一化显示，原始 min/max 进 debug；
  - 标量/字符串 → 归 `debug_info`；`list[dict]` → 归 `tables`（UI 用 `st.dataframe` 展示）；
  - 其余 ndarray（`gx`/`gy`/未选中的 mask）→ 归 `aux_images`，逐步详情里可视化；
  - **dict 里的彩图按 RGB**（对齐带教 `draw_detections` 返回 RGB），ndarray 直返的彩图仍按 BGR，二者并存互不干扰。

> 另外框架把控件 key 从 `op.id__key` 改成了 `uid__key` 以支持「同一算子在流水线里多次使用」，但这**只在 `app.py` 内部**，算子作者无感知。

## 三、总览对照表

| 规格 | 现有算子 id | 状态 |
|---|---|---|
| 3.1 global_threshold | —— | ❌ 缺失 |
| 3.2 otsu_threshold | `otsu` | 🟡 部分（缺 debug 返阈值） |
| 3.3 adaptive_threshold | `adaptive_thresh` | 🟢 基本覆盖 |
| 3.4 robust_zscore_threshold | `anomaly_detect` | 🟡 算法需换（mean/std → median/MAD） |
| 3.5 morphology_operation | `morph_open_close` | 🟡 缺 erode/dilate/gradient |
| 3.6 tophat_detection | `tophat_bottomhat` | 🟡 缺可选 threshold |
| 3.7 gradient_detection | `sobel_scharr` | 🟡 缺 gx/gy/direction 输出 |
| 3.8 laplacian_detection | `laplacian` | 🟡 缺可选 threshold |
| 3.9 canny_detection | `canny` | 🟢 基本覆盖（缺 l2_gradient） |
| 3.10 dog_detection | `dog_log`(DoG) | 🟡 参数/模式需对齐 |
| 3.11 log_detection | `dog_log`(LoG) | 🟡 建议拆独立函数 |
| 3.12 multiscale_blob_detection | —— | ❌ 缺失（规格标「时间允许」，优先级最低） |
| 3.13 connected_component_analysis | `connected_components` | 🟡 缺 list[dict] 统计输出 |
| 3.14 draw_detections | `roi_overlay` | 🟡 缺 mask_overlay/contour 模式 |

## 四、逐条差距分析

> **统一改法方向（先读）：** 新建 `operators/detection_core.py` 放**纯函数层**（纯 numpy/cv2，零 Streamlit、零 Operator 依赖，签名严格照规格、返回 dict）；`detection.py` 里的 `Operator` 类改成**薄包装**——`apply` 调对应 core 函数、把 dict 直接 `return`（框架 `unpack_result` 接管解包与显示）。这样纯函数可被 `tests/` 单测，UI 由框架统一渲染。

### 3.1 global_threshold —— ❌ 全新
- **规格**：`global_threshold(image, threshold, mode="bright") -> dict`；mode ∈ bright(`>thr`)/dark(`<thr`)/abs(`|image|>thr`)；输出 `score_map`(image 或 abs) + `mask`。
- **现状**：无。`anomaly_detect` 是 mean±kσ 的统计阈值，不是固定阈值。
- **差距**：整个算子缺失。
- **改法**：`detection_core.global_threshold`；新增一个 `GlobalThreshold(Operator)` 薄包装，params = threshold(float) + mode(choice)。

### 3.2 otsu_threshold —— 🟡
- **规格**：`otsu_threshold(image, mode="bright") -> dict`；内部可转 uint8 做 Otsu；**把 otsu 阈值写进 `debug_info`**。
- **现状**：`otsu`（mode: Otsu 自动/手动阈值 + invert），只返回二值 ndarray，**算出的阈值丢失**。
- **差距**：阈值未外露；mode 语义是「自动/手动」而非 bright/dark。
- **改法**：core 函数返回 `{"mask":..., "debug_info":{"otsu_threshold": t}}`；bright/dark 对应是否 invert。

### 3.3 adaptive_threshold —— 🟢
- **规格**：`adaptive_threshold(image, block_size=51, C=5.0, mode="bright") -> dict`；block_size 强制奇数；建议测 block_size∈{31,51,101}、C∈{3,5,10}。
- **现状**：`adaptive_thresh`（method: Gaussian/Mean, block_size 默认 11, C 默认 2, invert），已强制奇数（step=2）。
- **差距**：默认值（11→51、C 2→5）；mode bright/dark 化（现用 invert 表达，等价，建议对齐命名）。
- **改法**：调默认值 + 输出 dict；method 保留是加分项。

### 3.4 robust_zscore_threshold —— 🟡（带教标注「非常重要的基础检测算子」）
- **规格**：`robust_zscore_threshold(image, threshold=4.0, mode="abs") -> dict`；先算 **robust z-score**（`(x - median) / (1.4826·MAD)`），再 bright(`Z>thr`)/dark(`Z<-thr`)/abs(`|Z|>thr`)。
- **现状**：`anomaly_detect` 用的是 **mean ± k·std**（非鲁棒），mode 是 正/负/双向。
- **差距**：**统计量要从 mean/std 换成 median/MAD**（对离群更鲁棒，这正是带教强调的点）；输出 dict（score_map = Z 图）。
- **改法**：`detection_core.robust_zscore` + `robust_zscore_threshold`；可保留 `anomaly_detect` 或直接替换（建议新增独立算子，避免破坏已验收行为）。

### 3.5 morphology_operation —— 🟡
- **规格**：`morphology_operation(mask, operation, kernel_size=5, iterations=1, kernel_shape="rect") -> dict`；operation ∈ erode/dilate/open/close/**gradient**；kernel_shape ∈ rect/ellipse/cross。
- **现状**：`morph_open_close` 只有 开/闭，核形状/迭代已支持。
- **差距**：缺 **erode / dilate / gradient** 三种 operation。
- **改法**：扩 `op` 的 choices 到 5 种（复用现有 `_make_kernel`）。

### 3.6 tophat_detection —— 🟡
- **规格**：`tophat_detection(image, kernel_size=15, mode="white", threshold=None) -> dict`；white/black；**threshold=None 只出 score_map，不二值化**；给了 threshold 才出 mask。
- **现状**：`tophat_bottomhat`（Top-hat/Bottom-hat, 核大小/形状），无阈值化选项。
- **差距**：缺可选 `threshold` → mask 分支。
- **改法**：core 函数按 threshold 是否 None 决定是否加 mask 键。

### 3.7 gradient_detection —— 🟡
- **规格**：`gradient_detection(image, method="sobel", ksize=3, threshold=None) -> dict`；输出 **gx / gy / gradient_magnitude / gradient_direction / mask**；score_map = `sqrt(gx²+gy²)`。
- **现状**：`sobel_scharr` 只返回幅值图（一张 ndarray）。
- **差距**：缺 gx/gy/方向图/可选 mask 的完整输出。
- **改法**：core 函数返回多键 dict；`gx/gy/direction` 会自动进 `aux_images` 展示，`magnitude` 作 score_map。

### 3.8 laplacian_detection —— 🟡
- **规格**：`laplacian_detection(image, ksize=3, threshold=None) -> dict`；score_map = `|Laplacian|`；给 threshold 出 mask。
- **现状**：`laplacian` 返回 abs 响应图。
- **差距**：缺可选 threshold → mask。
- **改法**：加 threshold 分支、输出 dict。

### 3.9 canny_detection —— 🟢
- **规格**：`canny_detection(image, low_threshold=50, high_threshold=150, aperture_size=3, l2_gradient=True) -> dict`。
- **现状**：`canny`（thresh1/thresh2/aperture + `validate` 校验高>低），缺 `l2_gradient` 参数。
- **差距**：补 `l2_gradient`(bool) 参数；输出 dict（edge mask）。
- **改法**：加一个 bool Param；`validate` 逻辑保留。

### 3.10 / 3.11 dog_detection / log_detection —— 🟡
- **规格**：拆成两个函数。`dog_detection(image, sigma1=1.0, sigma2=2.0, threshold=None, mode="abs")`（DoG = G1−G2，bright/dark/abs）；`log_detection(image, sigma=2.0, threshold=None)`（高斯→Laplacian→abs→threshold）。
- **现状**：`dog_log` 一个算子合并两法，DoG 用 sigma+sigma_ratio 表达。
- **差距**：DoG 参数化为独立 sigma1/sigma2；补 bright/dark/abs 模式与可选 threshold；建议按规格**拆两个纯函数**（UI 上可保留合并算子调 core，或拆两个算子，任选）。
- **改法**：`detection_core.dog_detection` / `log_detection` 两函数；Operator 层可继续合并或拆分。

### 3.12 multiscale_blob_detection —— ❌（优先级最低，规格标「时间允许」）
- **规格**：`multiscale_blob_detection(image, sigmas=[1,2,4,8], method="dog", threshold=None) -> dict`；输出 `score_map`（多尺度响应最大值）+ `best_scale_map`（每像素最优尺度）+ mask。
- **现状**：无。
- **改法**：core 里对 sigmas 逐尺度算 DoG/LoG，取 `np.maximum.reduce` 得 score_map、`argmax` 得 best_scale_map。`best_scale_map` 自动进 aux 展示。**最后做**。

### 3.13 connected_component_analysis —— 🟡（改动较大）
- **规格**：`connected_component_analysis(mask, image=None, min_area=5, max_area=None) -> list[dict]`；每区域含 `label/area/bbox/centroid/width/height/aspect_ratio/mean_intensity/max_intensity/min_intensity`；按 min/max_area 过滤。**只出数据，不画图。**
- **现状**：`connected_components` 直接在图上画框+编号返回 BGR 图，**区域属性不外露**（无 centroid/aspect_ratio/强度统计）。
- **差距**：需**拆成两层**——分析层出 `list[dict]`（本条），绘制层（3.14）吃 mask+components 画图。
- **改法**：`detection_core.connected_component_analysis` 返回纯 `list[dict]`（用 `cv2.connectedComponentsWithStats` + 逐区域算强度统计）。Operator 层若想在流水线里出可视化，可包装成「分析→draw_detections」两步，或一个算子内部先分析再画、`return {"overlay": rgb, "components": comps}`（components 自动进表格）。

### 3.14 draw_detections —— 🟡
- **规格**：`draw_detections(image, mask, components, mode="bbox") -> np.ndarray`（**RGB uint8**）；mode ∈ bbox / mask_overlay（半透明叠加）/ contour（画轮廓）。
- **现状**：`roi_overlay` 只有 bbox 一种，且自带阈值化（吃原图不吃 mask/components）。
- **差距**：缺 mask_overlay / contour 两模式；输入契约改为吃 mask + components。
- **改法**：`detection_core.draw_detections`（返回 RGB，框架按 RGB 显示不再转色）；Operator 层组合 3.13→3.14。

## 五、参数命名对照（规格 → 现有 Param.key，建议统一）

| 规格参数 | 现有 key | 建议 |
|---|---|---|
| `threshold` | `thresh` / `thresh1`/`thresh2` | 新算子用 `threshold`，旧算子保留以免破坏 state |
| `block_size` | `block_size` | 一致 ✅ |
| `kernel_size` | `ksize` | 新算子跟规格用 `kernel_size` 或沿用 `ksize`（统一即可） |
| `low/high_threshold` | `thresh1`/`thresh2` | Canny 补 `l2_gradient` 时可顺带对齐 |
| `min_area`/`max_area` | `area_min`/`area_max` | 连通域重构时对齐规格命名 |

## 六、实施顺序建议与验收标准

**优先级**（带教强调 + 改动小优先）：
1. **3.4 robust_zscore**（带教点名的重点基础算子）；
2. 3.1 global_threshold、3.7 gradient 完整输出（补 gx/gy/direction）、3.13+3.14 连通域拆分（这三块信息量最大）；
3. 3.2/3.3/3.5/3.6/3.8/3.9/3.10/3.11 的补参数、补模式、补 debug；
4. 3.12 multiscale（时间允许再做）。

**每条验收**：
- 纯函数层加进 `tests/smoke_test.py`（合成图跑一遍，断言 dict 键齐、mask 是 0/255、score_map 是 float）；
- 现有 `python tests/smoke_test.py` 全绿（`unpack_result` 能吃你的 dict）；
- `streamlit run app.py` 里把该算子加进流水线，逐步详情能看到 mask/score_map/aux/表格。

## 七、交接动作

1. `git pull` 拿框架层最新代码（含 `base.py` dict 契约、`app.py` 流水线编排器、`tests/smoke_test.py`）。
2. 新建 `operators/detection_core.py` 写纯函数，`detection.py` 里 Operator 薄包装调它、`return` dict。
3. **跨参数校验**仍在算子类里覆盖 `validate(kwargs)`（如 global/adaptive 的模式约束），`app.py` 不用动。
4. 有疑问同步框架 owner（成江梓豪）——`base.py`/`app.py` 归 owner 维护、你不用改。
