"""A 组 · 校正与归一化算子（成江梓豪）。管线通货：单通道灰度 uint8。"""
import cv2
import numpy as np

from .base import Operator, Param, register, ensure_gray


@register
class DarkCorrection(Operator):
    id = "dark_correction"
    name_cn = "暗场校正 (Dark)"
    group = "校正"
    params = [
        Param("dark_ref", "暗场参考帧（可选，不传则减暗电平）", "image"),
        Param("dark_level", "暗电平（无参考帧时统一减去）", "int_input", default=0, lo=0, hi=255,
              help="**暗电平范围：0 ~ 255**！"),
    ]

    def apply(self, img, dark_ref=None, dark_level=0, **kw):
        g = ensure_gray(img).astype(np.int16)
        if dark_ref is not None:
            d = ensure_gray(dark_ref)
            if d.shape[:2] != g.shape[:2]:
                d = cv2.resize(d, (g.shape[1], g.shape[0]))
            g = g - d.astype(np.int16)          # I - Dark
        else:
            g = g - int(dark_level)
        return np.clip(g, 0, 255).astype(np.uint8)


@register
class FlatCorrection(Operator):
    id = "flat_correction"
    name_cn = "平场校正 (Flat)"
    group = "校正"
    params = [
        Param("flat_ref", "平场参考帧（可选，不传则用高斯估计光照场）", "image"),
        Param("sigma", "伪平场高斯 σ（无参考帧时，越大越平滑）", "float", default=40.0, lo=5.0, hi=150.0, step=5.0),
        Param("target_mean", "校正后目标均值", "int", default=128, lo=1, hi=255, step=1),
    ]

    def apply(self, img, flat_ref=None, sigma=40.0, target_mean=128, **kw):
        g = ensure_gray(img).astype(np.float32)
        if flat_ref is not None:
            flat = ensure_gray(flat_ref).astype(np.float32)
            if flat.shape[:2] != g.shape[:2]:
                flat = cv2.resize(flat, (g.shape[1], g.shape[0]))
        else:
            # 大核高斯估计缓变光照场（伪平场）
            flat = cv2.GaussianBlur(g, (0, 0), sigmaX=float(sigma))
        flat = np.where(flat < 1e-3, 1e-3, flat)      # 防除零
        out = g / flat * float(target_mean)           # (I)/(Flat)·mean
        return np.clip(out, 0, 255).astype(np.uint8)


@register
class BrightnessNorm(Operator):
    id = "brightness_norm"
    name_cn = "亮度 / 灰度归一化"
    group = "校正"
    params = [
        Param("method", "方法", "choice", default="minmax", choices=["minmax", "zscore", "clahe"]),
        Param("clip", "CLAHE clipLimit", "float", default=2.0, lo=1.0, hi=10.0, step=0.5),
        Param("tile", "CLAHE tileGridSize", "int", default=8, lo=2, hi=32, step=1),
    ]

    def apply(self, img, method="minmax", clip=2.0, tile=8, **kw):
        g = ensure_gray(img)
        if method == "minmax":
            out = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)
        elif method == "zscore":
            f = g.astype(np.float32)
            out = np.clip((f - f.mean()) / (f.std() + 1e-6) * 50 + 128, 0, 255)
        else:  # clahe
            clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile)))
            out = clahe.apply(g)
        return out.astype(np.uint8)


@register
class Destripe(Operator):
    id = "destripe"
    name_cn = "行列归一化 · 去条纹"
    group = "校正"
    params = [
        Param("axis", "条纹方向", "choice", default="列（竖条纹）", choices=["列（竖条纹）", "行（横条纹）"]),
        Param("method", "统计量", "choice", default="median", choices=["median", "mean"]),
    ]

    def apply(self, img, axis="列（竖条纹）", method="median", **kw):
        g = ensure_gray(img).astype(np.float32)
        # 竖条纹 = 每列有固定偏置 → 沿行(axis=0)聚合得每列统计量后减去
        ax = 0 if axis.startswith("列") else 1
        if method == "median":
            stat = np.median(g, axis=ax, keepdims=True)
        else:
            stat = np.mean(g, axis=ax, keepdims=True)
        out = g - stat + g.mean()
        return np.clip(out, 0, 255).astype(np.uint8)
