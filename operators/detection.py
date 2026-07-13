"""B 组 · 检测 / 边缘 / 形态算子 —— 由龚天昊填充。

======================== 加算子只需 3 步 ========================
1) 写一个继承 Operator 的类，覆盖 id / name_cn / group / params。
2) 实现 apply(self, img, **参数)：
   - img 收到的是单通道灰度 uint8(0-255)，默认也返回单通道灰度 uint8；
   - 唯一例外：ROI/overlay 类算子返回 3 通道 BGR 彩色图（app 自动转 RGB 显示）。
3) 在类上方加 @register。app 会自动生成勾选框和参数控件，你不用碰 UI。
* params 里每个 Param.key 必须与 apply 的关键字参数名字一致；id 全局唯一。
* group 建议用 "检测" / "边缘" / "形态"（决定侧栏分组与管线顺序）。
=================================================================

下面 OtsuThreshold 是一个可运行示例（灰度返回），照它加即可。
文件末尾另有一个「彩色返回」的骨架示例，演示 overlay 类算子怎么写。
"""
import cv2
import numpy as np

from .base import Operator, Param, register, ensure_gray


# ──────────────────── 检测组 ────────────────────

@register
class OtsuThreshold(Operator):
    id = "otsu"
    name_cn = "二值化"
    group = "检测"
    params = [
        Param("mode", "阈值模式", "choice", default="Otsu 自动",
              choices=["Otsu 自动", "手动阈值"]),
        Param("thresh", "手动阈值", "int_input", default=128, lo=0, hi=255,
              help="**手动阈值范围：0 ~ 255**！超出此范围将无法输入！",
              show_when={"mode": "手动阈值"}),
        Param("invert", "反相（暗缺陷取白）", "bool", default=False),
    ]

    def apply(self, img, mode="Otsu 自动", thresh=128, invert=False, **kw):
        g = ensure_gray(img)
        flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        if mode == "Otsu 自动":
            _, out = cv2.threshold(g, 0, 255, flag + cv2.THRESH_OTSU)
        else:  # 手动阈值
            _, out = cv2.threshold(g, float(thresh), 255, flag)
        return out


@register
class AdaptiveThreshold(Operator):
    """自适应阈值检出：局部窗口内动态计算阈值，适合光照不均匀场景。"""
    id = "adaptive_thresh"
    name_cn = "自适应阈值检出"
    group = "检测"
    params = [
        Param("method", "自适应方法", "choice", default="Gaussian",
              choices=["Gaussian", "Mean"],
              help="**Gaussian**：加权平均（边缘更平滑）；**Mean**：简单平均（更快）"),
        Param("block_size", "邻域块大小（奇数）", "int", default=11, lo=3, hi=99, step=2,
              help="**范围：3 ~ 99（必须是奇数）**！越大考虑邻域越广，适合光照变化缓慢的场景"),
        Param("C", "常数 C（从均值中减去）", "int_input", default=2, lo=-20, hi=20,
              help="**范围：-20 ~ 20**！正值=阈值更低（更多白色），负值=阈值更高（更多黑色）"),
        Param("invert", "反相", "bool", default=False),
    ]

    def apply(self, img, method="Gaussian", block_size=11, C=2, invert=False, **kw):
        g = ensure_gray(img)
        adapt_method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == "Gaussian" \
            else cv2.ADAPTIVE_THRESH_MEAN_C
        thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        bs = int(block_size) | 1  # 强制奇数
        out = cv2.adaptiveThreshold(g, 255, adapt_method, thresh_type, bs, float(C))
        return out


@register
class AnomalyDetect(Operator):
    """正负异常检出：像素超出 mean ± k×std 视为异常，可选正/负/双向。"""
    id = "anomaly_detect"
    name_cn = "正负异常检出"
    group = "检测"
    params = [
        Param("mode", "异常方向", "choice", default="双向",
              choices=["正异常（偏亮）", "负异常（偏暗）", "双向"]),
        Param("k", "k 倍率（越大阈值越宽松）", "float", default=3.0, lo=0.5, hi=20.0, step=0.5,
              help="**范围：0.5 ~ 20.0**！k=3 约 0.3% 像素被判为异常（符合 3σ 原则）；值越大检出越少"),
    ]

    def apply(self, img, mode="双向", k=3.0, **kw):
        g = ensure_gray(img).astype(np.float32)
        mu, sigma = g.mean(), g.std()
        lo_bound = mu - k * sigma
        hi_bound = mu + k * sigma
        if mode == "正异常（偏亮）":
            mask = g > hi_bound
        elif mode == "负异常（偏暗）":
            mask = g < lo_bound
        else:  # 双向
            mask = (g > hi_bound) | (g < lo_bound)
        out = np.zeros_like(g, dtype=np.uint8)
        out[mask] = 255
        return out


@register
class DogLog(Operator):
    """DoG / LoG 点状缺陷检测：DoG=两高斯之差，LoG=高斯拉普拉斯。
    核大小自动按 ksize = 2*ceil(3*sigma) + 1 计算。"""
    id = "dog_log"
    name_cn = "DoG / LoG 点状缺陷"
    group = "检测"
    params = [
        Param("method", "方法", "choice", default="DoG",
              choices=["DoG", "LoG"],
              help="**DoG**：两高斯之差（适合不同尺度点）；**LoG**：高斯拉普拉斯（适合单尺度点）"),
        Param("sigma", "σ（高斯核半径）", "float", default=1.5, lo=0.3, hi=10.0, step=0.1,
              help="**范围：0.3 ~ 10.0**！σ 越大检测到的点越大；核大小自动计算为 2*ceil(3σ)+1"),
        Param("sigma_ratio", "DoG σ2/σ1 比例", "float", default=1.6, lo=1.1, hi=3.0, step=0.1,
              help="**范围：1.1 ~ 3.0**！仅 DoG 模式；σ2 = σ × 比例，必须 > 1",
              show_when={"method": "DoG"}),
        Param("scale", "输出缩放系数", "float", default=1.0, lo=0.1, hi=5.0, step=0.1,
              help="**范围：0.1 ~ 5.0**！放大输出以增强细节"),
    ]

    def apply(self, img, method="DoG", sigma=1.5, sigma_ratio=1.6, scale=1.0, **kw):
        g = ensure_gray(img).astype(np.float32)
        sigma1 = float(sigma)

        if method == "DoG":
            sigma2 = sigma1 * float(sigma_ratio)
            blur1 = cv2.GaussianBlur(g, (0, 0), sigmaX=sigma1)
            blur2 = cv2.GaussianBlur(g, (0, 0), sigmaX=sigma2)
            out = np.abs(blur1 - blur2) * float(scale)
        else:  # LoG
            # 自动计算核大小：ksize = 2 * ceil(3 * sigma) + 1
            ksize = int(2 * np.ceil(3 * sigma1) + 1)
            ksize = ksize | 1  # 确保奇数
            out = np.abs(cv2.Laplacian(
                cv2.GaussianBlur(g, (0, 0), sigmaX=sigma1),
                cv2.CV_32F, ksize=ksize
            )) * float(scale)
        return np.clip(out, 0, 255).astype(np.uint8)


# ──────────────────── 边缘组 ────────────────────

@register
class SobelScharr(Operator):
    """Sobel / Scharr 梯度：计算 x/y 方向梯度并合并为幅值图。"""
    id = "sobel_scharr"
    name_cn = "Sobel / Scharr 梯度"
    group = "边缘"
    params = [
        Param("method", "方法", "choice", default="Sobel",
              choices=["Sobel", "Scharr"]),
        Param("ksize", "Sobel 核大小（奇数，Scharr 忽略）", "int", default=3, lo=1, hi=31, step=2),
        Param("scale", "缩放系数", "float", default=1.0, lo=0.1, hi=10.0, step=0.1),
    ]

    def apply(self, img, method="Sobel", ksize=3, scale=1.0, **kw):
        g = ensure_gray(img)
        ddepth = cv2.CV_32F
        sc = float(scale)
        if method == "Scharr":
            gx = cv2.Scharr(g, ddepth, 1, 0, scale=sc)
            gy = cv2.Scharr(g, ddepth, 0, 1, scale=sc)
        else:
            ks = int(ksize) | 1
            gx = cv2.Sobel(g, ddepth, 1, 0, ksize=ks, scale=sc)
            gy = cv2.Sobel(g, ddepth, 0, 1, ksize=ks, scale=sc)
        mag = cv2.magnitude(gx, gy)
        return np.clip(mag, 0, 255).astype(np.uint8)


@register
class LaplacianOp(Operator):
    """Laplacian 二阶梯度：对噪声敏感，常需先高斯平滑。"""
    id = "laplacian"
    name_cn = "Laplacian"
    group = "边缘"
    params = [
        Param("ksize", "核大小", "choice", default=3, choices=[1, 3, 5, 7],
              help="**1**：3×3（快速）；**3/5/7**：对应 3×3/5×5/7×7"),
        Param("scale", "缩放系数", "float", default=1.0, lo=0.1, hi=10.0, step=0.1,
              help="**范围：0.1 ~ 10.0**！放大输出增强细节"),
    ]

    def apply(self, img, ksize=3, scale=1.0, **kw):
        g = ensure_gray(img)
        lap = cv2.Laplacian(g, cv2.CV_32F, ksize=int(ksize), scale=float(scale))
        return np.clip(np.abs(lap), 0, 255).astype(np.uint8)


@register
class CannyEdge(Operator):
    """Canny 边缘检测：双阈值 + 非极大值抑制 + 滞后跟踪。
    高阈值通常为低阈值的 2~3 倍。"""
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
    ]

    def validate(self, kwargs):
        if kwargs.get("thresh2", 150) <= kwargs.get("thresh1", 50):
            return f"高阈值 ({kwargs['thresh2']}) 必须大于低阈值 ({kwargs['thresh1']})"
        return None

    def apply(self, img, thresh1=50, thresh2=150, aperture=3, **kw):
        g = ensure_gray(img)
        return cv2.Canny(g, float(thresh1), float(thresh2), apertureSize=int(aperture))


# ──────────────────── 形态组 ────────────────────

def _make_kernel(ksize, shape):
    """构造形态学结构元。shape: 0=矩形, 1=椭圆, 2=十字。"""
    ks = int(ksize) | 1  # 强制奇数
    shapes = {"矩形": cv2.MORPH_RECT, "椭圆": cv2.MORPH_ELLIPSE, "十字": cv2.MORPH_CROSS}
    return cv2.getStructuringElement(shapes.get(shape, cv2.MORPH_RECT), (ks, ks))


@register
class MorphOpenClose(Operator):
    """形态学开闭运算：开运算去小白点，闭运算填小黑洞。"""
    id = "morph_open_close"
    name_cn = "形态学开闭运算"
    group = "形态"
    params = [
        Param("op", "运算", "choice", default="开运算",
              choices=["开运算", "闭运算"],
              help="**开运算**：腐蚀+膨胀 → 去小白点；**闭运算**：膨胀+腐蚀 → 填小黑洞"),
        Param("ksize", "核大小（奇数）", "int", default=5, lo=1, hi=31, step=2,
              help="**范围：1 ~ 31**！奇数，越大影响范围越广"),
        Param("kernel_shape", "核形状", "choice", default="矩形",
              choices=["矩形", "椭圆", "十字"],
              help="**矩形**：各向同性；**椭圆**：圆角；**十字**：十字形"),
        Param("iterations", "迭代次数", "int", default=1, lo=1, hi=20, step=1,
              help="**范围：1 ~ 20**！次数越多效果越强"),
    ]

    def apply(self, img, op="开运算", ksize=5, kernel_shape="矩形", iterations=1, **kw):
        g = ensure_gray(img)
        kernel = _make_kernel(ksize, kernel_shape)
        morph_op = cv2.MORPH_OPEN if op == "开运算" else cv2.MORPH_CLOSE
        return cv2.morphologyEx(g, morph_op, kernel, iterations=int(iterations))


@register
class TopHatBottomHat(Operator):
    """Top-hat 提取比邻域亮的细节，Bottom-hat 提取比邻域暗的细节。"""
    id = "tophat_bottomhat"
    name_cn = "Top-hat / Bottom-hat"
    group = "形态"
    params = [
        Param("op", "运算", "choice", default="Top-hat",
              choices=["Top-hat", "Bottom-hat"],
              help="**Top-hat**：原图-开运算 → 提取亮细节；**Bottom-hat**：闭运算-原图 → 提取暗细节"),
        Param("ksize", "核大小（奇数）", "int", default=15, lo=1, hi=99, step=2,
              help="**范围：1 ~ 99**！奇数，越大邻域越广，适合更大尺度细节"),
        Param("kernel_shape", "核形状", "choice", default="矩形",
              choices=["矩形", "椭圆", "十字"],
              help="**矩形**：各向同性；**椭圆**：圆角；**十字**：十字形"),
    ]

    def apply(self, img, op="Top-hat", ksize=15, kernel_shape="矩形", **kw):
        g = ensure_gray(img)
        kernel = _make_kernel(ksize, kernel_shape)
        morph_op = cv2.MORPH_TOPHAT if op == "Top-hat" else cv2.MORPH_BLACKHAT
        return cv2.morphologyEx(g, morph_op, kernel)


@register
class ConnectedComponents(Operator):
    """连通域分析：对二值图做连通域标注，过滤面积后画框 + 编号，返回 BGR 彩色图。"""
    id = "connected_components"
    name_cn = "连通域分析"
    group = "形态"
    params = [
        Param("area_min", "最小面积", "int_input", default=10, lo=1, hi=1000000,
              help="**范围：1 ~ 1000000**！小于此面积的连通域被过滤"),
        Param("area_max", "最大面积", "int_input", default=100000, lo=1, hi=10000000,
              help="**范围：1 ~ 10000000**！大于此面积的连通域被过滤"),
        Param("box_color", "框色", "choice", default="红",
              choices=["红", "绿", "蓝", "黄"],
              help="选择框的颜色"),
    ]

    def validate(self, kwargs):
        if kwargs.get("area_max", 100000) <= kwargs.get("area_min", 10):
            return f"最大面积 ({kwargs['area_max']}) 必须大于最小面积 ({kwargs['area_min']})"
        return None

    def apply(self, img, area_min=10, area_max=100000, box_color="红", **kw):
        g = ensure_gray(img)
        # 如果输入已是二值图直接用，否则 Otsu 自动二值化
        if not np.array_equal(g, np.clip(g, 0, 1) * 255):
            _, g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(g)
        vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        colors = {"红": (0, 0, 255), "绿": (0, 255, 0), "蓝": (255, 0, 0), "黄": (0, 255, 255)}
        bgr = colors.get(box_color, (0, 0, 255))
        count = 0
        for i in range(1, n):  # 跳过背景 0
            x, y, w, h, area = stats[i]
            if area < int(area_min) or area > int(area_max):
                continue
            count += 1
            cv2.rectangle(vis, (x, y), (x + w, y + h), bgr, 2)
            cv2.putText(vis, str(count), (x, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1, cv2.LINE_AA)
        # 左上角汇总
        cv2.putText(vis, f"count={count}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, bgr, 2, cv2.LINE_AA)
        return vis  # BGR


@register
class RoiOverlay(Operator):
    """ROI 框选 overlay：阈值分割 → 连通域 → 画框 + 面积标注，返回 BGR 彩色图。"""
    id = "roi_overlay"
    name_cn = "ROI 框选 overlay"
    group = "形态"
    params = [
        Param("thresh", "阈值（0=Otsu 自动）", "int", default=0, lo=0, hi=255, step=1,
              help="**范围：0 ~ 255**！0=Otsu 自动计算阈值"),
        Param("invert", "反相（暗缺陷取白）", "bool", default=True,
              help="勾选后暗缺陷被标为白色，亮缺陷为黑色"),
        Param("area_min", "最小面积", "int_input", default=10, lo=1, hi=1000000,
              help="**范围：1 ~ 1000000**！小于此面积的连通域被过滤"),
        Param("show_area", "显示面积数值", "bool", default=True,
              help="勾选后在框旁边显示连通域面积"),
    ]

    def apply(self, img, thresh=0, invert=True, area_min=10, show_area=True, **kw):
        g = ensure_gray(img)
        # 二值化
        if int(thresh) == 0:
            flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
            _, mask = cv2.threshold(g, 0, 255, flag + cv2.THRESH_OTSU)
        else:
            flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
            _, mask = cv2.threshold(g, float(thresh), 255, flag)
        # 连通域
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        count = 0
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < int(area_min):
                continue
            count += 1
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
            label = str(count)
            if show_area:
                label += f" a={area}"
            cv2.putText(vis, label, (x, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, f"defects={count}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        return vis  # BGR
