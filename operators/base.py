"""算子注册表 + 统一接口（两人共用，改这里双方都受影响 → 由框架 owner 维护）。

【接口契约】
- 每个算子 = 一个继承 `Operator` 的类 + `@register` 装饰器。
- `apply(img, **参数)`：
    * 入参 img 默认是**单通道灰度 uint8（0–255）**；
    * 返回默认也是**单通道灰度 uint8（0–255）**；
    * 唯一例外：ROI/overlay 类算子返回 **3 通道 BGR 彩色图**（app 会自动转 RGB 显示）。
- `params` 里每个 `Param.key` 必须与 `apply()` 的关键字参数名一致。
- `id` 全局唯一；`group` 用于侧栏分组（取值见 GROUP_ORDER）。
- 需要跨参数校验时覆盖 `validate(kwargs)`：返回提示文案（str）则 app 在侧栏警告，返回 None 表示通过。
"""
from __future__ import annotations

from dataclasses import dataclass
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


# 侧栏分组顺序 = 默认管线执行顺序（校正 → 去噪 → 检测 → 边缘 → 形态 → 其他）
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
