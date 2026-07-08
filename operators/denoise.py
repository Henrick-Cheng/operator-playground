"""A 组 · 去噪算子（成江梓豪）。Gaussian / Median / Bilateral / Non-local Means。"""
import cv2

from .base import Operator, Param, register, ensure_gray


@register
class Denoise(Operator):
    id = "denoise"
    name_cn = "去噪 (Gaussian/Median/Bilateral/NLM)"
    group = "去噪"
    params = [
        Param("method", "方法", "choice", default="gaussian",
              choices=["gaussian", "median", "bilateral", "nlm"]),
        Param("ksize", "核大小（奇数，Gaussian/Median）", "int", default=5, lo=1, hi=31, step=2),
        Param("sigma", "Gaussian σ（0=按核自动）", "float", default=0.0, lo=0.0, hi=20.0, step=0.5),
        Param("d", "Bilateral 邻域直径", "int", default=9, lo=1, hi=25, step=2),
        Param("sigma_color", "Bilateral σColor", "int", default=75, lo=1, hi=200, step=1),
        Param("sigma_space", "Bilateral σSpace", "int", default=75, lo=1, hi=200, step=1),
        Param("h", "NLM 滤波强度 h（越大越平滑）", "int", default=10, lo=1, hi=50, step=1),
    ]

    def apply(self, img, method="gaussian", ksize=5, sigma=0.0,
              d=9, sigma_color=75, sigma_space=75, h=10, **kw):
        g = ensure_gray(img)
        k = int(ksize) | 1  # 强制奇数
        if method == "gaussian":
            return cv2.GaussianBlur(g, (k, k), float(sigma))
        if method == "median":
            return cv2.medianBlur(g, k)
        if method == "bilateral":
            return cv2.bilateralFilter(g, int(d), float(sigma_color), float(sigma_space))
        # non-local means
        return cv2.fastNlMeansDenoising(g, None, float(h), 7, 21)
