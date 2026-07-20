"""B 组 · 检测 / 边缘 / 形态算子 —— Operator 薄包装层。

每个 Operator 的 apply() 调 detection_core.py 里的纯函数，返回 dict。
框架 unpack_result() 自动解包：mask > image > score_map 优先级选下游图，
gx/gy/direction 等进 aux_images，list[dict] 进 tables。

不碰 base.py / app.py / A 组文件。
"""
import cv2
import numpy as np

from .base import Operator, Param, register, ensure_gray
from .detection_core import (
    global_threshold as _global_threshold,
    otsu_threshold as _otsu_threshold,
    adaptive_threshold as _adaptive_threshold,
    robust_zscore_threshold as _robust_zscore,
    morphology_operation as _morphology,
    tophat_detection as _tophat,
    gradient_detection as _gradient,
    laplacian_detection as _laplacian,
    canny_detection as _canny,
    dog_detection as _dog,
    log_detection as _log,
    multiscale_blob_detection as _multiscale,
    connected_component_analysis as _cca,
    draw_detections as _draw,
)


# ──────────────────── 检测组 ────────────────────

@register
class GlobalThreshold(Operator):
    """3.1 全局阈值二值化。"""
    id = "global_threshold"
    name_cn = "全局阈值二值化"
    group = "检测"
    params = [
        Param("threshold", "阈值", "int_input", default=128, lo=0, hi=255,
              help="**范围：0 ~ 255**！超过此范围将无法输入！"),
        Param("mode", "检出模式", "choice", default="亮缺陷 (bright)",
              choices=["亮缺陷 (bright)", "暗缺陷 (dark)", "双向 (abs)"],
              help="**bright**：image > thr；**dark**：image < thr；**abs**：|image| > thr"),
    ]

    def apply(self, img, threshold=128, mode="亮缺陷 (bright)", **kw):
        mode_map = {"亮缺陷 (bright)": "bright", "暗缺陷 (dark)": "dark", "双向 (abs)": "abs"}
        return _global_threshold(img, float(threshold), mode=mode_map.get(mode, "bright"))


@register
class OtsuThreshold(Operator):
    """3.2 Otsu 阈值二值化。"""
    id = "otsu"
    name_cn = "Otsu 阈值二值化"
    group = "检测"
    params = [
        Param("mode", "阈值模式", "choice", default="Otsu 自动",
              choices=["Otsu 自动", "手动阈值"]),
        Param("thresh", "手动阈值", "int_input", default=128, lo=0, hi=255,
              help="**手动阈值范围：0 ~ 255**！超出此范围将无法输入！",
              show_when={"mode": "手动阈值"}),
        Param("detect_mode", "检出方向", "choice", default="亮缺陷 (bright)",
              choices=["亮缺陷 (bright)", "暗缺陷 (dark)"],
              help="**bright**：前景亮；**dark**：前景暗"),
    ]

    def apply(self, img, mode="Otsu 自动", thresh=128, detect_mode="亮缺陷 (bright)", **kw):
        mode_map = {"亮缺陷 (bright)": "bright", "暗缺陷 (dark)": "dark"}
        core_mode = mode_map.get(detect_mode, "bright")
        if mode == "Otsu 自动":
            result = _otsu_threshold(img, mode=core_mode)
        else:
            # 手动阈值复用 global_threshold
            result = _global_threshold(img, float(thresh), mode=core_mode)
        return result


@register
class AdaptiveThreshold(Operator):
    """3.3 自适应阈值检出。"""
    id = "adaptive_thresh"
    name_cn = "自适应阈值检出"
    group = "检测"
    params = [
        Param("block_size", "邻域块大小（奇数）", "int", default=51, lo=3, hi=99, step=2,
              help="**范围：3 ~ 99（必须是奇数）**！越大考虑邻域越广"),
        Param("C", "常数 C", "float", default=5.0, lo=-20.0, hi=20.0, step=0.5,
              help="**范围：-20 ~ 20**！正值=阈值更低（更多白色），负值=阈值更高"),
        Param("mode", "检出方向", "choice", default="亮缺陷 (bright)",
              choices=["亮缺陷 (bright)", "暗缺陷 (dark)"],
              help="**bright**：亮缺陷；**dark**：暗缺陷"),
    ]

    def apply(self, img, block_size=51, C=5.0, mode="亮缺陷 (bright)", **kw):
        mode_map = {"亮缺陷 (bright)": "bright", "暗缺陷 (dark)": "dark"}
        return _adaptive_threshold(img, block_size=int(block_size), C=float(C),
                                   mode=mode_map.get(mode, "bright"))


@register
class RobustZscore(Operator):
    """3.4 Robust Z-score 异常阈值（median/MAD，对离群更鲁棒）。"""
    id = "robust_zscore"
    name_cn = "Robust Z-score 异常检出"
    group = "检测"
    params = [
        Param("threshold", "Z 倍率", "float", default=4.0, lo=0.5, hi=20.0, step=0.5,
              help="**范围：0.5 ~ 20.0**！Z-score 阈值，越大检出越少；默认 4.0（比 3σ 更严格）"),
        Param("mode", "检出模式", "choice", default="双向 (abs)",
              choices=["亮缺陷 (bright)", "暗缺陷 (dark)", "双向 (abs)"],
              help="**bright**：Z > thr；**dark**：Z < -thr；**abs**：|Z| > thr"),
    ]

    def apply(self, img, threshold=4.0, mode="双向 (abs)", **kw):
        mode_map = {"亮缺陷 (bright)": "bright", "暗缺陷 (dark)": "dark", "双向 (abs)": "abs"}
        return _robust_zscore(img, threshold=float(threshold), mode=mode_map.get(mode, "abs"))


@register
class AnomalyDetect(Operator):
    """旧版正负异常检出（mean±k·std），保留兼容。"""
    id = "anomaly_detect"
    name_cn = "正负异常检出 (mean/std)"
    group = "检测"
    params = [
        Param("mode", "异常方向", "choice", default="双向",
              choices=["正异常（偏亮）", "负异常（偏暗）", "双向"]),
        Param("k", "k 倍率", "float", default=3.0, lo=0.5, hi=20.0, step=0.5,
              help="**范围：0.5 ~ 20.0**！k=3 约 0.3% 异常（3σ 原则）"),
    ]

    def apply(self, img, mode="双向", k=3.0, **kw):
        g = ensure_gray(img).astype(np.float32)
        mu, sigma = g.mean(), g.std()
        lo_bound = mu - k * sigma
        hi_bound = mu + k * sigma
        if mode == "正异常（偏亮）":
            mask = (g > hi_bound).astype(np.uint8) * 255
        elif mode == "负异常（偏暗）":
            mask = (g < lo_bound).astype(np.uint8) * 255
        else:
            mask = ((g > hi_bound) | (g < lo_bound)).astype(np.uint8) * 255
        return {"mask": mask, "score_map": g, "debug_info": {"mean": round(float(mu), 2),
                "std": round(float(sigma), 2), "k": float(k)}}


# ──────────────────── 边缘组 ────────────────────

@register
class GradientDetection(Operator):
    """3.7 Sobel / Scharr 梯度检测。"""
    id = "gradient_detection"
    name_cn = "Sobel / Scharr 梯度检测"
    group = "边缘"
    params = [
        Param("method", "方法", "choice", default="sobel",
              choices=["sobel", "scharr"],
              help="**sobel**：可调核大小；**scharr**：3×3 精度更高"),
        Param("ksize", "Sobel 核大小（奇数，scharr 忽略）", "int", default=3, lo=1, hi=31, step=2,
              show_when={"method": "sobel"}),
        Param("threshold", "二值化阈值（0=不二值化）", "float", default=0, lo=0, hi=255, step=1,
              help="**0 = 只出响应图不二值化**；设值后输出 mask"),
    ]

    def apply(self, img, method="sobel", ksize=3, threshold=0, **kw):
        thr = float(threshold) if threshold > 0 else None
        return _gradient(img, method=method, ksize=int(ksize), threshold=thr)


@register
class LaplacianDetection(Operator):
    """3.8 Laplacian 检测。"""
    id = "laplacian"
    name_cn = "Laplacian 检测"
    group = "边缘"
    params = [
        Param("ksize", "核大小", "choice", default=3, choices=[1, 3, 5, 7],
              help="**1**：3×3 快速；**3/5/7**：对应 3×3/5×5/7×7"),
        Param("threshold", "二值化阈值（0=不二值化）", "float", default=0, lo=0, hi=255, step=1,
              help="**0 = 只出响应图不二值化**；设值后输出 mask"),
    ]

    def apply(self, img, ksize=3, threshold=0, **kw):
        thr = float(threshold) if threshold > 0 else None
        return _laplacian(img, ksize=int(ksize), threshold=thr)


@register
class CannyDetection(Operator):
    """3.9 Canny 边缘检测。"""
    id = "canny"
    name_cn = "Canny 边缘检测"
    group = "边缘"
    params = [
        Param("thresh1", "低阈值", "int", default=50, lo=0, hi=255,
              help="**范围：0 ~ 255**！建议 30~100"),
        Param("thresh2", "高阈值", "int", default=150, lo=0, hi=255,
              help="**范围：0 ~ 255**！应为低阈值的 2~3 倍，且必须大于低阈值"),
        Param("aperture", "Sobel 孔径", "choice", default=3, choices=[3, 5, 7],
              help="**3**：3×3（快）；**5/7**：更精细但更慢"),
        Param("l2_gradient", "L2 梯度（更精确）", "bool", default=True,
              help="勾选：用 √(gx²+gy²)；不勾选：用 |gx|+|gy|（更快）"),
    ]

    def validate(self, kwargs):
        if kwargs.get("thresh2", 150) <= kwargs.get("thresh1", 50):
            return f"高阈值 ({kwargs['thresh2']}) 必须大于低阈值 ({kwargs['thresh1']})"
        return None

    def apply(self, img, thresh1=50, thresh2=150, aperture=3, l2_gradient=True, **kw):
        return _canny(img, low_threshold=float(thresh1), high_threshold=float(thresh2),
                      aperture_size=int(aperture), l2_gradient=bool(l2_gradient))


@register
class DogDetection(Operator):
    """3.10 DoG 点状缺陷检测。"""
    id = "dog_detection"
    name_cn = "DoG 点状缺陷检测"
    group = "边缘"
    params = [
        Param("sigma1", "σ1（小核）", "float", default=1.0, lo=0.3, hi=10.0, step=0.1,
              help="**范围：0.3 ~ 10.0**！小高斯核半径"),
        Param("sigma2", "σ2（大核，必须 > σ1）", "float", default=2.0, lo=0.3, hi=20.0, step=0.1,
              help="**范围：0.3 ~ 20.0**！大高斯核半径，必须 > σ1"),
        Param("threshold", "二值化阈值（0=不二值化）", "float", default=0, lo=0, hi=255, step=0.5,
              help="**0 = 只出响应图不二值化**；设值后输出 mask"),
        Param("mode", "检出模式", "choice", default="双向 (abs)",
              choices=["亮缺陷 (bright)", "暗缺陷 (dark)", "双向 (abs)"],
              help="**bright**：DoG > thr；**dark**：DoG < -thr；**abs**：|DoG| > thr"),
    ]

    def validate(self, kwargs):
        if kwargs.get("sigma2", 2.0) <= kwargs.get("sigma1", 1.0):
            return f"σ2 ({kwargs['sigma2']}) 必须大于 σ1 ({kwargs['sigma1']})"
        return None

    def apply(self, img, sigma1=1.0, sigma2=2.0, threshold=0, mode="双向 (abs)", **kw):
        mode_map = {"亮缺陷 (bright)": "bright", "暗缺陷 (dark)": "dark", "双向 (abs)": "abs"}
        thr = float(threshold) if threshold > 0 else None
        return _dog(img, sigma1=float(sigma1), sigma2=float(sigma2),
                    threshold=thr, mode=mode_map.get(mode, "abs"))


@register
class LogDetection(Operator):
    """3.11 LoG 点状缺陷检测。"""
    id = "log_detection"
    name_cn = "LoG 点状缺陷检测"
    group = "边缘"
    params = [
        Param("sigma", "σ（高斯核半径）", "float", default=2.0, lo=0.3, hi=10.0, step=0.1,
              help="**范围：0.3 ~ 10.0**！核大小自动计算为 2×ceil(3σ)+1"),
        Param("threshold", "二值化阈值（0=不二值化）", "float", default=0, lo=0, hi=255, step=0.5,
              help="**0 = 只出响应图不二值化**；设值后输出 mask"),
    ]

    def apply(self, img, sigma=2.0, threshold=0, **kw):
        thr = float(threshold) if threshold > 0 else None
        return _log(img, sigma=float(sigma), threshold=thr)


# ──────────────────── 形态组 ────────────────────

@register
class MorphologyOperation(Operator):
    """3.5 形态学操作：erode/dilate/open/close/gradient。"""
    id = "morphology"
    name_cn = "形态学操作"
    group = "形态"
    params = [
        Param("operation", "运算", "choice", default="open",
              choices=["erode", "dilate", "open", "close", "gradient"],
              help="**open**：去噪点；**close**：填孔洞；**erode**：收缩；**dilate**：膨胀；**gradient**：边界"),
        Param("ksize", "核大小（奇数）", "int", default=5, lo=1, hi=31, step=2,
              help="**范围：1 ~ 31**！奇数，越大影响范围越广"),
        Param("kernel_shape", "核形状", "choice", default="rect",
              choices=["rect", "ellipse", "cross"],
              help="**rect**：矩形；**ellipse**：椭圆；**cross**：十字"),
        Param("iterations", "迭代次数", "int", default=1, lo=1, hi=20, step=1,
              help="**范围：1 ~ 20**！次数越多效果越强"),
    ]

    def apply(self, img, operation="open", ksize=5, kernel_shape="rect", iterations=1, **kw):
        return _morphology(img, operation=operation, kernel_size=int(ksize),
                           iterations=int(iterations), kernel_shape=kernel_shape)


@register
class TopHatDetection(Operator):
    """3.6 White/Black Top-hat 检测。"""
    id = "tophat"
    name_cn = "Top-hat 检测"
    group = "形态"
    params = [
        Param("mode", "模式", "choice", default="white",
              choices=["white", "black"],
              help="**white**：亮细节；**black**：暗细节"),
        Param("ksize", "核大小（奇数）", "int", default=15, lo=1, hi=99, step=2,
              help="**范围：1 ~ 99**！越大邻域越广"),
        Param("kernel_shape", "核形状", "choice", default="rect",
              choices=["rect", "ellipse", "cross"]),
        Param("threshold", "二值化阈值（0=不二值化）", "float", default=0, lo=0, hi=255, step=1,
              help="**0 = 只出 Top-hat 响应图不二值化**；设值后输出 mask"),
    ]

    def apply(self, img, mode="white", ksize=15, kernel_shape="rect", threshold=0, **kw):
        thr = float(threshold) if threshold > 0 else None
        return _tophat(img, kernel_size=int(ksize), mode=mode, threshold=thr)


@register
class ConnectedComponentAnalysis(Operator):
    """3.13 + 3.14 连通域分析 + ROI overlay 可视化。"""
    id = "connected_components"
    name_cn = "连通域分析 + Overlay"
    group = "形态"
    params = [
        Param("min_area", "最小面积", "int_input", default=5, lo=1, hi=1000000,
              help="**范围：1 ~ 1000000**！小于此面积的连通域被过滤"),
        Param("max_area", "最大面积", "int_input", default=100000, lo=1, hi=10000000,
              help="**范围：1 ~ 10000000**！大于此面积的连通域被过滤"),
        Param("draw_mode", "绘制模式", "choice", default="bbox",
              choices=["bbox", "mask_overlay", "contour"],
              help="**bbox**：画框；**mask_overlay**：半透明叠加；**contour**：画轮廓"),
    ]

    def validate(self, kwargs):
        if kwargs.get("max_area", 100000) <= kwargs.get("min_area", 5):
            return f"最大面积 ({kwargs['max_area']}) 必须大于最小面积 ({kwargs['min_area']})"
        return None

    def apply(self, img, min_area=5, max_area=100000, draw_mode="bbox", **kw):
        g = ensure_gray(img)
        # 如果输入不是二值图，先 Otsu 自动二值化
        src = g.copy()
        if not np.array_equal(g, np.clip(g, 0, 1) * 255):
            _, g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        comps = _cca(g, image=src, min_area=int(min_area), max_area=int(max_area))
        vis = _draw(src, g, comps, mode=draw_mode)

        return {
            "mask": g,
            "overlay": vis,  # dict 里的彩图按 RGB（draw_detections 已返回 RGB）
            "components": comps,
            "debug_info": {"count": len(comps)},
        }


@register
class MultiscaleBlobDetection(Operator):
    """3.12 多尺度 DoG / LoG blob 检测（P3）。"""
    id = "multiscale_blob"
    name_cn = "多尺度 Blob 检测"
    group = "检测"
    params = [
        Param("method", "方法", "choice", default="dog",
              choices=["dog", "log"],
              help="**dog**：差高斯；**log**：高斯拉普拉斯"),
        Param("sigmas", "尺度列表（逗号分隔）", "choice", default="1,2,4,8",
              choices=["1,2,4,8", "1,2,4", "2,4,8,16"]),
        Param("threshold", "二值化阈值（0=不二值化）", "float", default=0, lo=0, hi=255, step=0.5,
              help="**0 = 只出响应图不二值化**"),
    ]

    def apply(self, img, method="dog", sigmas="1,2,4,8", threshold=0, **kw):
        sigma_list = [float(s) for s in sigmas.split(",")]
        thr = float(threshold) if threshold > 0 else None
        return _multiscale(img, sigmas=sigma_list, method=method, threshold=thr)
