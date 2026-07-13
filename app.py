"""传统图像算子可视化 Playground —— Streamlit 主程序（框架 owner 维护）。

流程：上传图像 → 侧栏勾选算子 → 调参数 → 点「处理」→ 左右对比 + 逐算子耗时。
运行：streamlit run app.py
"""
import time

import cv2
import numpy as np
import streamlit as st

from operators.base import REGISTRY, GROUP_ORDER, Param
import operators  # noqa: F401  触发所有算子注册

st.set_page_config(page_title="图像算子可视化 Playground", layout="wide")
st.title("🧰 传统图像算子可视化 Playground")
st.caption("上传图像 → 侧栏勾选算子 → 调参数 → 点「处理」→ 左右对比 + 逐算子耗时")


def decode_image(file, gray=False):
    data = np.frombuffer(file.getvalue(), np.uint8)
    flag = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    return cv2.imdecode(data, flag)


def to_display(img):
    """把 BGR / 灰度 ndarray 转成 st.image 可正确显示的形式（BGR→RGB）。"""
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def render_param(op, p: Param):
    """按 Param.kind 渲染一个控件并返回其值。算子作者无需关心这里。"""
    key = f"{op.id}__{p.key}"
    if p.kind == "int":
        return st.slider(p.label, int(p.lo), int(p.hi), int(p.default), int(p.step or 1), key=key, help=p.help)
    if p.kind == "int_input":
        lo = int(p.lo) if p.lo is not None else None
        hi = int(p.hi) if p.hi is not None else None
        help_text = p.help if p.help else f"**范围：{lo} ~ {hi}**"
        if help_text.endswith("。"):
            help_text = help_text[:-1] + "！"
        elif not help_text.endswith("！"):
            help_text += "！"
        val = st.number_input(p.label, value=int(p.default), min_value=lo, max_value=hi, help=help_text, key=key)
        return val
    if p.kind == "float":
        return st.slider(p.label, float(p.lo), float(p.hi), float(p.default), float(p.step or 0.1), key=key, help=p.help)
    if p.kind == "float_input":
        lo = float(p.lo) if p.lo is not None else None
        hi = float(p.hi) if p.hi is not None else None
        help_text = p.help if p.help else f"**范围：{lo} ~ {hi}**"
        if help_text.endswith("。"):
            help_text = help_text[:-1] + "！"
        elif not help_text.endswith("！"):
            help_text += "！"
        val = st.number_input(p.label, value=float(p.default), min_value=lo, max_value=hi, help=help_text, key=key)
        return val
    if p.kind == "bool":
        return st.checkbox(p.label, value=bool(p.default), key=key)
    if p.kind == "choice":
        idx = p.choices.index(p.default) if p.default in (p.choices or []) else 0
        return st.selectbox(p.label, p.choices, index=idx, key=key)
    if p.kind == "image":
        f = st.file_uploader(p.label, type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key=key)
        return decode_image(f, gray=True) if f is not None else None
    return None


# ---------------- 侧栏：① 输入 ----------------
st.sidebar.header("① 输入")
st.sidebar.caption("支持拖拽上传或点击选择：PNG / JPG / JPEG / BMP / TIF")
up = st.sidebar.file_uploader("上传图像", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
as_gray = st.sidebar.checkbox("输入转灰度（推荐，钢板为灰度场景）", value=True)

# ---------------- 侧栏：② 选择算子 + 调参 ----------------
st.sidebar.header("② 选择算子并调参")

# 按 group 归类，再按 GROUP_ORDER 排管线顺序
groups: dict[str, list] = {}
for op in REGISTRY.values():
    groups.setdefault(op.group, []).append(op)
ordered_groups = [g for g in GROUP_ORDER if g in groups] + \
                 [g for g in groups if g not in GROUP_ORDER]

selected = []  # [(op, kwargs), ...] 按管线顺序
for g in ordered_groups:
    st.sidebar.subheader(g)
    for op in groups[g]:
        if st.sidebar.checkbox(op.name_cn, key=f"chk__{op.id}"):
            with st.sidebar.expander(f"⚙️ {op.name_cn} 参数", expanded=True):
                kwargs = {}
                param_prefix = f"{op.id}__"
                for p in op.params:
                    # 检查条件显示
                    should_show = True
                    if p.show_when:
                        dep_key, dep_val = list(p.show_when.items())[0]
                        dep_full_key = param_prefix + dep_key
                        current_val = st.session_state.get(dep_full_key, p.default)
                        if str(current_val) != str(dep_val):
                            should_show = False

                    if should_show:
                        # 渲染控件
                        val = render_param(op, p)
                        kwargs[p.key] = val
                    else:
                        # 不渲染，使用默认值
                        kwargs[p.key] = p.default

                # Canny 验证：高阈值必须大于低阈值
                if op.id == "canny":
                    thresh1 = kwargs.get("thresh1", 50)
                    thresh2 = kwargs.get("thresh2", 150)
                    if thresh2 <= thresh1:
                        st.sidebar.warning(f"⚠️ Canny: 高阈值 ({thresh2}) 必须大于低阈值 ({thresh1})！")

                # 连通域分析验证：最大面积必须大于最小面积
                if op.id == "connected_components":
                    area_min = kwargs.get("area_min", 10)
                    area_max = kwargs.get("area_max", 100000)
                    if area_max <= area_min:
                        st.sidebar.warning(f"⚠️ 连通域分析: 最大面积 ({area_max}) 必须大于最小面积 ({area_min})！")

            selected.append((op, kwargs))

run = st.sidebar.button("🚀 处理", type="primary", use_container_width=True)

# ---------------- 主区 ----------------
if up is None:
    st.info("👈 请在左侧上传一张图像。")
    st.stop()

raw = decode_image(up, gray=False)
pipe_in = to_gray(raw) if as_gray else raw

col1, col2 = st.columns(2)
col1.subheader("输入图像 · Original")
col1.image(to_display(raw), use_container_width=True)
col2.subheader("输出图像 · Processed")

if not run:
    col2.info("勾选算子并点「🚀 处理」。")
    st.stop()
if not selected:
    col2.warning("未勾选任何算子。")
    st.stop()

# 串行执行 + 逐算子计时
cur = pipe_in.copy()
timings, steps = [], []
for op, kwargs in selected:
    t0 = time.perf_counter()
    cur = op.apply(cur, **kwargs)
    dt = (time.perf_counter() - t0) * 1000
    timings.append({"算子": op.name_cn, "耗时(ms)": round(dt, 2)})
    steps.append((op.name_cn, cur.copy()))

col2.image(to_display(cur), use_container_width=True)

st.divider()
left, right = st.columns([1, 1])
with left:
    st.subheader("⏱️ 逐算子耗时")
    st.table(timings)
    st.metric("总耗时", f"{sum(t['耗时(ms)'] for t in timings):.2f} ms")
with right:
    st.subheader("🔎 中间步骤")
    if st.checkbox("展开每一步输出", value=False):
        for name, im in steps:
            st.caption(name)
            st.image(to_display(im), use_container_width=True)
