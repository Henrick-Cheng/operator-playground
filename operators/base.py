"""算子注册表 + 统一接口（两人共用，改这里双方都受影响 → 由框架 owner 维护）。

【接口契约】
- 每个算子 = 一个继承 `Operator` 的类 + `@register` 装饰器。
- `apply(img, **参数)` 的返回值，框架支持两种形式（见 `unpack_result`）：
    A) **ndarray**（向后兼容，A/B 组现有算子都是这种）：
       * 入参 img 默认是**单通道灰度 uint8（0–255）**；
       * 返回默认也是**单通道灰度 uint8（0–255）**；
       * 唯一例外：ROI/overlay 类算子返回 **3 通道 BGR 彩色图**（app 会自动转 RGB 显示）。
    B) **dict**（对齐带教 3.x 规格，供后续 B 组纯函数层直接返回）：
       * 约定键：`mask` / `score_map` / `image`(或 `overlay`) / `debug_info` / 其余 ndarray / list[dict]；
       * **dict 里的彩图统一按 RGB**（对齐带教 `draw_detections` 规格），与 ndarray 直接返回的 BGR 并存，
         框架用 `StepResult.channels` 区分、显示端不会双重转色；
       * 下游管线拿到的图由 `unpack_result` 的优先级挑选（mask > image/overlay > score_map > 首个 ndarray）。
- `params` 里每个 `Param.key` 必须与 `apply()` 的关键字参数名一致。
- `id` 全局唯一；`group` 用于侧栏分组（取值见 GROUP_ORDER）。
- 需要跨参数校验时覆盖 `validate(kwargs)`：返回提示文案（str）则 app 在侧栏警告，返回 None 表示通过。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np


@dataclass
class Param:
    """一个可调参数的声明。app 据 kind 自动渲染控件，算子作者完全不碰 UI。"""
    key: str                       # 与 apply() 的关键字参数名一致
    label: str                     # 界面显示名
    kind: str                      # "int" | "float" | "int_input" | "float_input" | "choice" | "bool" | "image"
    default: Any = None
    lo: Optional[float] = None     # int/float 下限（int_input/float_input 用于验证）
    hi: Optional[float] = None     # int/float 上限（int_input/float_input 用于验证）
    step: Optional[float] = None   # int/float 步长
    choices: Optional[list] = None # choice 选项
    help: Optional[str] = None     # 帮助提示文本（支持 Markdown）
    show_when: Optional[dict] = None  # 条件显示：{"param_key": "expected_value"}，当指定参数等于该值时才显示


class Operator:
    """算子基类。子类需覆盖类属性 id/name_cn/group/params 与方法 apply()。"""
    id: str = ""
    name_cn: str = ""
    group: str = "其他"
    params: list[Param] = []

    def apply(self, img: np.ndarray, **kwargs) -> np.ndarray:
        raise NotImplementedError

    def validate(self, kwargs: dict) -> Optional[str]:
        """跨参数校验钩子。返回警告文案则 app 在侧栏提示；返回 None 表示参数合法。"""
        return None


# 侧栏「选择算子」下拉的分组排序（校正 → 去噪 → 检测 → 边缘 → 形态 → 其他）。
# 注意：这只决定选单里算子的呈现顺序；**执行顺序由用户在流水线编排器里自行排列**，不再等于本顺序。
GROUP_ORDER = ["校正", "去噪", "检测", "边缘", "形态", "其他"]

REGISTRY: dict[str, Operator] = {}


def register(cls):
    """类装饰器：实例化算子并登记到 REGISTRY。用法：@register 放在算子类上方。"""
    op = cls()
    if not op.id:
        raise ValueError(f"{cls.__name__} 缺少 id")
    if op.id in REGISTRY:
        raise ValueError(f"算子 id 重复: {op.id}（{cls.__name__}）")
    REGISTRY[op.id] = op
    return cls


def ensure_gray(img: np.ndarray) -> np.ndarray:
    """保证单通道灰度 uint8。算子内部统一先过一遍，防止收到彩色图时崩。"""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


# ============================================================================
# 返回值契约：apply() 可返回 ndarray（向后兼容）或 dict（带教 3.x 规格）。
# 框架用 unpack_result() 统一解包成 StepResult，算子作者无需关心下面这些。
# 纯 numpy，无 Streamlit 依赖，可被冒烟测试直接调用。
# ============================================================================

@dataclass
class StepResult:
    """一步算子执行后的规范化结果。"""
    output: np.ndarray                              # 传给下游算子的图（uint8）
    channels: str = "gray"                          # "gray" | "bgr" | "rgb"，供显示端正确转色
    aux_images: dict = field(default_factory=dict)  # 展示用中间产物 ndarray（gx/gy/未选中的 mask 等）
    debug_info: dict = field(default_factory=dict)  # 标量/字符串（如 otsu 阈值、score_map 的 min/max）
    tables: dict = field(default_factory=dict)      # {键名: list[dict]}，如连通域统计


def to_u8(arr: np.ndarray) -> np.ndarray:
    """把任意数值图规范到 uint8：uint8 直通；bool/0-1 mask ×255；float 图 min-max 归一化。"""
    a = np.asarray(arr)
    if a.dtype == np.uint8:
        return a
    if a.dtype == bool:
        return (a.astype(np.uint8)) * 255
    a = a.astype(np.float64)
    amin, amax = float(a.min()), float(a.max())
    # 值域已在 0/1 内（典型 0-1 mask）→ 直接 ×255；否则 min-max 归一化
    if amin >= 0.0 and amax <= 1.0:
        return np.clip(a * 255.0, 0, 255).astype(np.uint8)
    if amax - amin < 1e-9:
        return np.clip(a, 0, 255).astype(np.uint8)
    return ((a - amin) / (amax - amin) * 255.0).astype(np.uint8)


# 下游输出的挑选优先级：mask（管线通货）> 可视化彩图 > score_map（兜底）
_OUTPUT_PRIORITY = ("mask", "image", "overlay", "score_map")


def unpack_result(ret) -> StepResult:
    """把 apply() 的返回值（ndarray 或 dict）规范化为 StepResult。

    ndarray → 直通（3 通道按 BGR，兼容现有 overlay 算子）。
    dict    → 按 _OUTPUT_PRIORITY 挑选下游输出图；标量/str 归 debug_info、
              list 归 tables、其余 ndarray 归 aux_images。无任何 ndarray 则报错。
    """
    if isinstance(ret, np.ndarray):
        return StepResult(output=ret, channels="bgr" if ret.ndim == 3 else "gray")
    if not isinstance(ret, dict):
        raise TypeError(f"apply() 须返回 ndarray 或 dict，实际为 {type(ret).__name__}")

    debug_info: dict = {}
    tables: dict = {}
    ndarray_items: dict = {}       # 键 -> ndarray（保序，便于「首个 ndarray」兜底）
    for k, v in ret.items():
        if k == "debug_info" and isinstance(v, dict):
            debug_info.update(v)
        elif isinstance(v, np.ndarray):
            ndarray_items[k] = v
        elif isinstance(v, list):
            tables[k] = v
        elif isinstance(v, (int, float, bool, str)) or v is None:
            debug_info[k] = v
        else:
            debug_info[k] = repr(v)

    if not ndarray_items:
        raise ValueError("apply() 返回的 dict 里没有任何 ndarray，无法确定下游输出图")

    # 1) 按优先级挑选下游输出键；都没有则取首个 ndarray
    chosen_key = next((k for k in _OUTPUT_PRIORITY if k in ndarray_items),
                      next(iter(ndarray_items)))
    chosen = ndarray_items[chosen_key]

    # 2) channels：可视化彩图（image/overlay）的 3 通道按 RGB；其余灰度
    if chosen_key in ("image", "overlay") and chosen.ndim == 3:
        channels = "rgb"
    elif chosen.ndim == 3:
        channels = "bgr"
    else:
        channels = "gray"

    # 3) score_map 被选中当输出时，把原始 float 的 min/max 记进 debug 供参考
    if chosen_key == "score_map" and chosen.dtype != np.uint8:
        debug_info.setdefault("score_map_min", round(float(chosen.min()), 4))
        debug_info.setdefault("score_map_max", round(float(chosen.max()), 4))

    output = chosen if (chosen.dtype == np.uint8 and chosen_key in ("image", "overlay")) else to_u8(chosen)

    # 4) 其余 ndarray（含未被选中的 mask/score_map）进 aux_images 供展示
    aux_images = {k: v for k, v in ndarray_items.items() if k != chosen_key}

    return StepResult(output=output, channels=channels,
                      aux_images=aux_images, debug_info=debug_info, tables=tables)


def common_prefix_len(a: list, b: list) -> int:
    """两个签名列表的公共前缀长度。前缀缓存据此判断哪些步骤可复用。"""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def step_signature(op_id: str, kwargs: dict) -> str:
    """一步的内容签名，用于前缀缓存判定。**不含步骤 uid** → 内容相同即命中。

    标量用 `type:repr`（区分 1 / 1.0 / "1"）；ndarray 参数（暗场/平场参考帧）md5 其 bytes。
    """
    parts = [op_id]
    for k in sorted(kwargs):
        v = kwargs[k]
        if isinstance(v, np.ndarray):
            digest = hashlib.md5(np.ascontiguousarray(v).tobytes()).hexdigest()
            parts.append(f"{k}=nd:{v.shape}:{v.dtype}:{digest}")
        elif v is None:
            parts.append(f"{k}=None")
        else:
            parts.append(f"{k}={type(v).__name__}:{v!r}")
    return "|".join(parts)
