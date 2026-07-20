"""B 组 · 检测 / 边缘 / 形态 —— 纯函数层（对齐带教 3.1–3.14 规格）。

零 Streamlit / Operator 依赖，返回 dict（或 list[dict] / ndarray），
框架 unpack_result() 自动解包为 StepResult。

签名与返回值严格照带教规格，算子作者在 detection.py 里薄包装调这些函数即可。
"""
from __future__ import annotations

import cv2
import numpy as np


# ──────────────────── 工具函数 ────────────────────

def _ensure_gray(img: np.ndarray) -> np.ndarray:
    """保证单通道灰度 uint8。"""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def _make_kernel(kernel_size: int, kernel_shape: str = "rect") -> np.ndarray:
    """构造形态学结构元。kernel_shape: rect/ellipse/cross。"""
    ks = int(kernel_size) | 1  # 强制奇数
    shapes = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}
    return cv2.getStructuringElement(shapes.get(kernel_shape, cv2.MORPH_RECT), (ks, ks))


def _apply_threshold(score_map: np.ndarray, threshold: float | None,
                     mode: str = "abs") -> np.ndarray | None:
    """根据 mode 和 threshold 生成二值 mask。threshold=None 时返回 None。"""
    if threshold is None:
        return None
    if mode == "bright":
        return (score_map > threshold).astype(np.uint8) * 255
    elif mode == "dark":
        return (score_map < -threshold).astype(np.uint8) * 255
    else:  # abs
        return (np.abs(score_map) > threshold).astype(np.uint8) * 255


# ──────────────────── 3.1 全局阈值二值化 ────────────────────

def global_threshold(
    image: np.ndarray,
    threshold: float,
    mode: str = "bright",
) -> dict:
    """全局阈值二值化。

    mode:
        bright: image > threshold
        dark:   image < threshold
        abs:    abs(image) > threshold

    返回: {"score_map": ndarray, "mask": ndarray, "debug_info": {...}}
    """
    g = _ensure_gray(image).astype(np.float32)
    if mode == "bright":
        score_map = g
        mask = (g > threshold).astype(np.uint8) * 255
    elif mode == "dark":
        score_map = g
        mask = (g < threshold).astype(np.uint8) * 255
    else:  # abs
        score_map = np.abs(g)
        mask = (score_map > threshold).astype(np.uint8) * 255
    return {
        "score_map": score_map,
        "mask": mask,
        "debug_info": {"threshold": threshold, "mode": mode},
    }


# ──────────────────── 3.2 Otsu 阈值 ────────────────────

def otsu_threshold(
    image: np.ndarray,
    mode: str = "bright",
) -> dict:
    """Otsu 自动阈值二值化。阈值写入 debug_info。

    mode:
        bright: 前景亮（>阈值 → 白）
        dark:   前景暗（<阈值 → 白）

    返回: {"mask": ndarray, "score_map": ndarray, "debug_info": {"otsu_threshold": float}}
    """
    g = _ensure_gray(image)
    # 内部转 uint8 做 Otsu（已是 uint8 则直通）
    otsu_thresh, mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mode == "dark":
        # 反转：暗像素变白
        mask = 255 - mask
    score_map = g.astype(np.float32)
    return {
        "mask": mask,
        "score_map": score_map,
        "debug_info": {"otsu_threshold": float(otsu_thresh), "mode": mode},
    }


# ──────────────────── 3.3 自适应阈值 ────────────────────

def adaptive_threshold(
    image: np.ndarray,
    block_size: int = 51,
    C: float = 5.0,
    mode: str = "bright",
) -> dict:
    """自适应阈值二值化（局部窗口动态计算阈值）。

    block_size 必须是奇数（内部强制）。
    mode: bright（亮缺陷） / dark（暗缺陷）。

    返回: {"score_map": ndarray, "mask": ndarray, "debug_info": {...}}
    """
    g = _ensure_gray(image)
    bs = int(block_size) | 1  # 强制奇数
    if mode == "bright":
        thresh_type = cv2.THRESH_BINARY
    else:  # dark
        thresh_type = cv2.THRESH_BINARY_INV
    mask = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 thresh_type, bs, float(C))
    score_map = g.astype(np.float32)
    return {
        "score_map": score_map,
        "mask": mask,
        "debug_info": {"block_size": bs, "C": float(C), "mode": mode},
    }


# ──────────────────── 3.4 Robust Z-score 异常阈值 ────────────────────

def robust_zscore_threshold(
    image: np.ndarray,
    threshold: float = 4.0,
    mode: str = "abs",
) -> dict:
    """Robust Z-score 异常检测（median / MAD，对离群更鲁棒）。

    Z = (x - median) / (1.4826 * MAD)
    mode:
        bright: Z > threshold
        dark:   Z < -threshold
        abs:    |Z| > threshold

    返回: {"score_map": Z图(float), "mask": ndarray, "debug_info": {"median", "MAD"}}
    """
    g = _ensure_gray(image).astype(np.float64)
    med = np.median(g)
    mad = np.median(np.abs(g - med))
    scale = 1.4826 * mad if mad > 1e-6 else 1.0  # 防 MAD=0
    z = (g - med) / scale

    if mode == "bright":
        mask = (z > threshold).astype(np.uint8) * 255
    elif mode == "dark":
        mask = (z < -threshold).astype(np.uint8) * 255
    else:  # abs
        mask = (np.abs(z) > threshold).astype(np.uint8) * 255

    return {
        "score_map": z.astype(np.float32),
        "mask": mask,
        "debug_info": {"median": round(float(med), 2), "MAD": round(float(mad), 2),
                        "threshold": float(threshold), "mode": mode},
    }


# ──────────────────── 3.5 形态学基础操作 ────────────────────

def morphology_operation(
    mask: np.ndarray,
    operation: str,
    kernel_size: int = 5,
    iterations: int = 1,
    kernel_shape: str = "rect",
) -> dict:
    """形态学操作：erode / dilate / open / close / gradient。

    返回: {"score_map": ndarray, "mask": ndarray}
    """
    g = _ensure_gray(mask)
    kernel = _make_kernel(kernel_size, kernel_shape)
    op_map = {
        "erode": cv2.erode,
        "dilate": cv2.dilate,
    }
    morph_map = {
        "open": cv2.MORPH_OPEN,
        "close": cv2.MORPH_CLOSE,
        "gradient": cv2.MORPH_GRADIENT,
    }
    if operation in op_map:
        result = op_map[operation](g, kernel, iterations=int(iterations))
    elif operation in morph_map:
        result = cv2.morphologyEx(g, morph_map[operation], kernel, iterations=int(iterations))
    else:
        raise ValueError(f"不支持的形态学操作: {operation}")

    return {
        "score_map": result.astype(np.float32),
        "mask": result,
        "debug_info": {"operation": operation, "kernel_size": int(kernel_size),
                        "kernel_shape": kernel_shape, "iterations": int(iterations)},
    }


# ──────────────────── 3.6 Top-hat 检测 ────────────────────

def tophat_detection(
    image: np.ndarray,
    kernel_size: int = 15,
    mode: str = "white",
    threshold: float | None = None,
) -> dict:
    """White/Black Top-hat 检测。threshold=None 只出 score_map 不二值化。

    mode: white(亮细节) / black(暗细节)。

    返回: {"score_map": ndarray, "mask"?: ndarray}
    """
    g = _ensure_gray(image)
    kernel = _make_kernel(kernel_size, "rect")
    if mode == "white":
        result = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, kernel)
    else:  # black
        result = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, kernel)

    d: dict = {
        "score_map": result.astype(np.float32),
        "debug_info": {"mode": mode, "kernel_size": int(kernel_size)},
    }
    mask = _apply_threshold(result.astype(np.float32), threshold, "bright")
    if mask is not None:
        d["mask"] = mask
    return d


# ──────────────────── 3.7 Sobel / Scharr 梯度检测 ────────────────────

def gradient_detection(
    image: np.ndarray,
    method: str = "sobel",
    ksize: int = 3,
    threshold: float | None = None,
) -> dict:
    """梯度检测，输出 gx/gy/magnitude/direction/mask。

    method: sobel / scharr。
    threshold=None 只出 score_map 不二值化。

    返回: {"score_map": magnitude, "gx": ..., "gy": ..., "gradient_direction": ..., "mask"?: ...}
    """
    g = _ensure_gray(image)
    ddepth = cv2.CV_32F
    if method == "scharr":
        gx = cv2.Scharr(g, ddepth, 1, 0)
        gy = cv2.Scharr(g, ddepth, 0, 1)
    else:
        ks = int(ksize) | 1
        gx = cv2.Sobel(g, ddepth, 1, 0, ksize=ks)
        gy = cv2.Sobel(g, ddepth, 0, 1, ksize=ks)

    magnitude = cv2.magnitude(gx, gy)
    direction = cv2.phase(gx, gy, angleInDegrees=True)

    d: dict = {
        "score_map": magnitude,
        "gx": gx,
        "gy": gy,
        "gradient_direction": direction,
        "debug_info": {"method": method, "ksize": int(ksize)},
    }
    mask = _apply_threshold(magnitude, threshold, "bright")
    if mask is not None:
        d["mask"] = mask
    return d


# ──────────────────── 3.8 Laplacian 检测 ────────────────────

def laplacian_detection(
    image: np.ndarray,
    ksize: int = 3,
    threshold: float | None = None,
) -> dict:
    """Laplacian 检测。threshold=None 只出 score_map 不二值化。

    返回: {"score_map": abs(Laplacian), "mask"?: ...}
    """
    g = _ensure_gray(image)
    ks = int(ksize)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=ks)
    score_map = np.abs(lap)

    d: dict = {
        "score_map": score_map,
        "debug_info": {"ksize": ks},
    }
    mask = _apply_threshold(score_map, threshold, "bright")
    if mask is not None:
        d["mask"] = mask
    return d


# ──────────────────── 3.9 Canny 边缘检测 ────────────────────

def canny_detection(
    image: np.ndarray,
    low_threshold: float = 50,
    high_threshold: float = 150,
    aperture_size: int = 3,
    l2_gradient: bool = True,
) -> dict:
    """Canny 边缘检测。

    返回: {"mask": edge_mask, "debug_info": {...}}
    """
    g = _ensure_gray(image)
    edge = cv2.Canny(g, float(low_threshold), float(high_threshold),
                     apertureSize=int(aperture_size), L2gradient=bool(l2_gradient))
    return {
        "mask": edge,
        "debug_info": {"low_threshold": float(low_threshold),
                        "high_threshold": float(high_threshold),
                        "aperture_size": int(aperture_size),
                        "l2_gradient": bool(l2_gradient)},
    }


# ──────────────────── 3.10 DoG 点状缺陷检测 ────────────────────

def dog_detection(
    image: np.ndarray,
    sigma1: float = 1.0,
    sigma2: float = 2.0,
    threshold: float | None = None,
    mode: str = "abs",
) -> dict:
    """DoG（Difference of Gaussians）点状缺陷检测。

    DoG = G1 - G2 (sigma1 < sigma2)。
    mode: bright/dark/abs。
    threshold=None 只出 score_map 不二值化。

    返回: {"score_map": DoG响应, "mask"?: ...}
    """
    g = _ensure_gray(image).astype(np.float32)
    g1 = cv2.GaussianBlur(g, (0, 0), sigmaX=float(sigma1))
    g2 = cv2.GaussianBlur(g, (0, 0), sigmaX=float(sigma2))
    dog = g1 - g2  # sigma1 < sigma2 → 中心亮点响应为正

    d: dict = {
        "score_map": dog,
        "debug_info": {"sigma1": float(sigma1), "sigma2": float(sigma2), "mode": mode},
    }
    mask = _apply_threshold(dog, threshold, mode)
    if mask is not None:
        d["mask"] = mask
    return d


# ──────────────────── 3.11 LoG 点状缺陷检测 ────────────────────

def log_detection(
    image: np.ndarray,
    sigma: float = 2.0,
    threshold: float | None = None,
) -> dict:
    """LoG（Laplacian of Gaussian）点状缺陷检测。

    流程：GaussianBlur → Laplacian → abs response → threshold。
    返回: {"score_map": abs(LoG), "mask"?: ...}
    """
    g = _ensure_gray(image).astype(np.float32)
    blurred = cv2.GaussianBlur(g, (0, 0), sigmaX=float(sigma))
    ksize = int(2 * np.ceil(3 * sigma) + 1) | 1
    log = cv2.Laplacian(blurred, cv2.CV_32F, ksize=ksize)
    score_map = np.abs(log)

    d: dict = {
        "score_map": score_map,
        "debug_info": {"sigma": float(sigma), "ksize": ksize},
    }
    mask = _apply_threshold(score_map, threshold, "bright")
    if mask is not None:
        d["mask"] = mask
    return d


# ──────────────────── 3.12 多尺度 DoG / LoG（P3） ────────────────────

def multiscale_blob_detection(
    image: np.ndarray,
    sigmas: list[float] | None = None,
    method: str = "dog",
    threshold: float | None = None,
) -> dict:
    """多尺度 blob 检测：逐尺度 DoG/LoG 取响应最大值。

    返回: {"score_map": 最大响应, "best_scale_map": 最优尺度索引, "mask"?: ...}
    """
    if sigmas is None:
        sigmas = [1.0, 2.0, 4.0, 8.0]
    g = _ensure_gray(image).astype(np.float32)
    responses = []
    for s in sigmas:
        if method == "dog":
            # 单尺度近似：G(sigma) - G(2*sigma)
            g1 = cv2.GaussianBlur(g, (0, 0), sigmaX=float(s))
            g2 = cv2.GaussianBlur(g, (0, 0), sigmaX=float(s * 2))
            resp = np.abs(g1 - g2)
        else:  # log
            blurred = cv2.GaussianBlur(g, (0, 0), sigmaX=float(s))
            ks = int(2 * np.ceil(3 * s) + 1) | 1
            resp = np.abs(cv2.Laplacian(blurred, cv2.CV_32F, ksize=ks))
        responses.append(resp)

    stack = np.stack(responses, axis=-1)
    score_map = np.max(stack, axis=-1)
    best_scale_map = np.argmax(stack, axis=-1).astype(np.float32)

    d: dict = {
        "score_map": score_map,
        "best_scale_map": best_scale_map,
        "debug_info": {"sigmas": sigmas, "method": method},
    }
    mask = _apply_threshold(score_map, threshold, "bright")
    if mask is not None:
        d["mask"] = mask
    return d


# ──────────────────── 3.13 连通域分析 ────────────────────

def connected_component_analysis(
    mask: np.ndarray,
    image: np.ndarray | None = None,
    min_area: int = 5,
    max_area: int | None = None,
) -> list[dict]:
    """连通域分析，返回每个区域的结构化统计 list[dict]。

    每个区域: {label, area, bbox, centroid, width, height, aspect_ratio,
              mean_intensity, max_intensity, min_intensity}
    """
    g = _ensure_gray(mask)
    # 确保是二值图
    if not np.array_equal(g, np.clip(g, 0, 1) * 255):
        _, g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(g)

    # 原图用于算强度统计
    src = _ensure_gray(image) if image is not None else g

    components = []
    for i in range(1, n):  # 跳过背景 0
        x, y, w, h, area = stats[i]
        if area < int(min_area):
            continue
        if max_area is not None and area > int(max_area):
            continue
        cx, cy = centroids[i]
        aspect_ratio = w / h if h > 0 else 0.0

        # 逐区域强度统计
        region_mask = labels == i
        region_pixels = src[region_mask]
        mean_int = float(np.mean(region_pixels)) if region_pixels.size > 0 else 0.0
        max_int = float(np.max(region_pixels)) if region_pixels.size > 0 else 0.0
        min_int = float(np.min(region_pixels)) if region_pixels.size > 0 else 0.0

        components.append({
            "label": i,
            "area": float(area),
            "bbox": [int(x), int(y), int(w), int(h)],
            "centroid": [round(float(cx), 1), round(float(cy), 1)],
            "width": float(w),
            "height": float(h),
            "aspect_ratio": round(aspect_ratio, 3),
            "mean_intensity": round(mean_int, 1),
            "max_intensity": round(max_int, 1),
            "min_intensity": round(min_int, 1),
        })
    return components


# ──────────────────── 3.14 ROI 框选与 Overlay 可视化 ────────────────────

def draw_detections(
    image: np.ndarray,
    mask: np.ndarray,
    components: list[dict],
    mode: str = "bbox",
) -> np.ndarray:
    """在原图上绘制检测结果，返回 RGB uint8 图像。

    mode: bbox / mask_overlay / contour。
    """
    g = _ensure_gray(image)
    vis = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)  # 灰度 → RGB

    if mode == "mask_overlay":
        # 半透明叠加 mask
        m = _ensure_gray(mask)
        color_mask = np.zeros_like(vis)
        color_mask[m > 0] = [255, 0, 0]  # 红色
        vis = cv2.addWeighted(vis, 0.7, color_mask, 0.3, 0)

    elif mode == "contour":
        # 画轮廓
        m = _ensure_gray(mask)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)

    else:  # bbox
        for i, comp in enumerate(components):
            x, y, w, h = comp["bbox"]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), 2)
            label = str(i + 1)
            if "area" in comp:
                label += f" a={int(comp['area'])}"
            cv2.putText(vis, label, (x, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)

    # 汇总
    cv2.putText(vis, f"count={len(components)}", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
    return vis  # RGB
