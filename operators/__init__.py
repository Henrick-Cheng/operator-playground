"""import 各算子模块以触发 @register 登记。新增算子文件后在这里加一行 import。"""
from . import correction  # noqa: F401  A组：校正/归一化
from . import denoise     # noqa: F401  A组：去噪
from . import detection   # noqa: F401  B组：检测/边缘/形态
