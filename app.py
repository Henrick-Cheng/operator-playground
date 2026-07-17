"""传统图像算子可视化 Playground —— Streamlit 主程序（框架 owner 维护）。

流程：上传图像 → 侧栏用「下拉选算子 + ➕添加」搭建处理流水线（可 ↑↓ 排序、✕ 删除、同一算子多次使用）
      → 调参**实时刷新**右侧结果 → 左右对比 + 逐步耗时（含前缀缓存命中标记）。
运行：streamlit run app.py

设计要点（算子作者不必关心，全在框架层）：
- 每步有稳定 uid，控件 key = f"{uid}__{p.key}" → 同算子多实例互不干扰、移动步骤时参数值自动跟随。
- ↑↓✕ 走 on_click 回调（在 rerun 开头、控件实例化前改动 pipeline，避免旧顺序渲染 + 双跑闪烁）。
- 前缀缓存：逐位比对每步内容签名，公共前缀直接复用上轮输出，只从首个变化步起重算。
"""
import time
import hashlib
import uuid

import cv2
import numpy as np
import streamlit as st

from operators.base import (
    REGISTRY, GROUP_ORDER, Param,
    unpack_result, to_u8, step_signature, common_prefix_len,
)
import operators  # noqa: F401  触发所有算子注册

st.set_page_config(page_title="图像算子可视化 Playground", layout="wide")
st.title("🧰 传统图像算子可视化 Playground")
st.caption("上传图像 → 搭建算子流水线（可排序）→ 调参实时刷新 → 左右对比 + 逐步耗时")


# ---------------- 工具函数 ----------------
def decode_image(file, gray=False):
    data = np.frombuffer(file.getvalue(), np.uint8)
    flag = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    return cv2.imdecode(data, flag)


def to_display(img, channels="bgr"):
    """把 ndarray 转成 st.image 可正确显示的形式。channels 指明来源色序：
    "bgr"（ndarray 直接返回的彩图）→ 转 RGB；"rgb"（dict 里的彩图）/"gray" → 直通。"""
    if img.ndim == 3 and channels == "bgr":
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def render_param(uid, p: Param):
    """按 Param.kind 渲染一个控件并返回其值。控件 key 绑 uid → 支持同算子多实例。"""
    key = f"{uid}__{p.key}"
    if p.kind == "int":
        return st.slider(p.label, int(p.lo), int(p.hi), int(p.default), int(p.step or 1), key=key, help=p.help)
    if p.kind == "int_input":
        lo = int(p.lo) if p.lo is not None else None
        hi = int(p.hi) if p.hi is not None else None
        help_text = p.help or f"范围：{lo} ~ {hi}"
        return st.number_input(p.label, value=int(p.default), min_value=lo, max_value=hi, help=help_text, key=key)
    if p.kind == "float":
        return st.slider(p.label, float(p.lo), float(p.hi), float(p.default), float(p.step or 0.1), key=key, help=p.help)
    if p.kind == "float_input":
        lo = float(p.lo) if p.lo is not None else None
        hi = float(p.hi) if p.hi is not None else None
        help_text = p.help or f"范围：{lo} ~ {hi}"
        return st.number_input(p.label, value=float(p.default), min_value=lo, max_value=hi, help=help_text, key=key)
    if p.kind == "bool":
        return st.checkbox(p.label, value=bool(p.default), key=key)
    if p.kind == "choice":
        idx = p.choices.index(p.default) if p.default in (p.choices or []) else 0
        return st.selectbox(p.label, p.choices, index=idx, key=key)
    if p.kind == "image":
        f = st.file_uploader(p.label, type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key=key)
        return decode_image(f, gray=True) if f is not None else None
    return None


# ---------------- 算子选单（按 GROUP_ORDER 排序）----------------
_groups: dict[str, list] = {}
for _op in REGISTRY.values():
    _groups.setdefault(_op.group, []).append(_op)
ORDERED_OPS = []
for _g in GROUP_ORDER:
    ORDERED_OPS += _groups.get(_g, [])
for _g in _groups:
    if _g not in GROUP_ORDER:
        ORDERED_OPS += _groups[_g]
ORDERED_OP_IDS = [op.id for op in ORDERED_OPS]


# ---------------- 流水线状态 + 增删移回调 ----------------
if "pipeline" not in st.session_state:
    st.session_state.pipeline = []   # [{"uid": str, "op_id": str}, ...]，只存骨架；参数值存于各控件 state


def cb_add():
    st.session_state.pipeline.append({"uid": uuid.uuid4().hex[:8],
                                      "op_id": st.session_state["add_select"]})


def cb_move(uid, delta):
    pl = st.session_state.pipeline
    i = next((k for k, s in enumerate(pl) if s["uid"] == uid), None)
    if i is None:
        return
    j = i + delta
    if 0 <= j < len(pl):
        pl[i], pl[j] = pl[j], pl[i]


def cb_del(uid):
    st.session_state.pipeline = [s for s in st.session_state.pipeline if s["uid"] != uid]
    # 清理该步遗留的控件 state（uid 是随机的，不清也不会撞新步骤，但显式清更干净）
    for k in [k for k in list(st.session_state.keys()) if k.startswith(f"{uid}__")]:
        del st.session_state[k]


# ---------------- 侧栏：① 输入 ----------------
st.sidebar.header("① 输入")
st.sidebar.caption("支持拖拽上传或点击选择：PNG / JPG / JPEG / BMP / TIF")
up = st.sidebar.file_uploader("上传图像", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
as_gray = st.sidebar.checkbox("输入转灰度（推荐，钢板为灰度场景）", value=True)

# ---------------- 侧栏：② 处理流水线 ----------------
st.sidebar.header("② 处理流水线")
st.sidebar.caption("下拉选算子 → ➕ 添加为一步；用 ↑↓ 调整顺序（顺序影响结果），✕ 删除。")
st.sidebar.selectbox(
    "选择算子", ORDERED_OP_IDS, key="add_select",
    format_func=lambda i: f"[{REGISTRY[i].group}] {REGISTRY[i].name_cn}",
)
st.sidebar.button("➕ 添加到流水线", on_click=cb_add, use_container_width=True)
auto_run = st.sidebar.toggle("⚡ 实时运行（调参即刷新）", value=True,
                             help="关闭后改用「▶ 运行」按钮触发，适合 NLM 等慢算子避免拖动卡顿。")

# 逐步渲染卡片，收集 (uid, op, kwargs, slot) 供主区执行
pipeline = st.session_state.pipeline
n_steps = len(pipeline)
steps = []
for idx, s in enumerate(pipeline):
    uid, op = s["uid"], REGISTRY[s["op_id"]]
    with st.sidebar.expander(f"{idx + 1}. {op.name_cn}", expanded=True):
        c1, c2, c3 = st.columns(3)
        c1.button("↑", key=f"up__{uid}", on_click=cb_move, args=(uid, -1),
                  disabled=(idx == 0), use_container_width=True)
        c2.button("↓", key=f"dn__{uid}", on_click=cb_move, args=(uid, +1),
                  disabled=(idx == n_steps - 1), use_container_width=True)
        c3.button("✕", key=f"del__{uid}", on_click=cb_del, args=(uid,), use_container_width=True)

        kwargs = {}
        defaults = {p.key: p.default for p in op.params}
        for p in op.params:
            # 条件显示：show_when 指定的参数（按本步 uid 取值）不等于期望值时不渲染、用默认值
            should_show = True
            if p.show_when:
                dep_key, dep_val = next(iter(p.show_when.items()))
                current_val = st.session_state.get(f"{uid}__{dep_key}", defaults.get(dep_key))
                if str(current_val) != str(dep_val):
                    should_show = False
            kwargs[p.key] = render_param(uid, p) if should_show else p.default

        msg = op.validate(kwargs)
        if msg:
            st.warning(f"⚠️ {msg}")
        slot = st.empty()   # 执行后回填本步「耗时 · 缓存」摘要或错误
    steps.append((uid, op, kwargs, slot))

# ---------------- 主区 ----------------
if up is None:
    st.info("👈 请在左侧上传一张图像。")
    st.stop()

raw = decode_image(up, gray=False)
pipe_in = to_gray(raw) if as_gray else raw

# 流水线顺序摘要
if steps:
    st.markdown("**当前流水线：** " + " → ".join(f"`{op.name_cn}`" for _, op, _, _ in steps))
else:
    st.info("👈 流水线为空：在左侧选择算子并点「➕ 添加到流水线」。")

col1, col2 = st.columns(2)
col1.subheader("输入图像 · Original")
col1.image(to_display(raw, "bgr"), use_container_width=True)
col2.subheader("输出图像 · Processed")

# 实时开关关闭时：改由「▶ 运行」按钮触发（等价旧版行为，慢算子逃生舱）
run_now = True
if not auto_run:
    run_now = st.sidebar.button("▶ 运行", type="primary", use_container_width=True)

if not steps:
    st.stop()
if not run_now:
    col2.info("已关闭实时运行，点侧栏「▶ 运行」查看结果。")
    st.stop()

# ---------------- 执行（带前缀缓存）----------------
if "cache" not in st.session_state:
    st.session_state.cache = {"input_sig": None, "sigs": [], "results": []}

input_sig = hashlib.md5(up.getvalue()).hexdigest() + f"|gray={as_gray}"
cache = st.session_state.cache
if cache["input_sig"] != input_sig:        # 换图 / 切换灰度 → 整表失效
    cache = {"input_sig": input_sig, "sigs": [], "results": []}

new_sigs = [step_signature(op.id, kwargs) for (_, op, kwargs, _) in steps]
common = common_prefix_len(cache["sigs"], new_sigs)

cur = pipe_in
rows = []                     # (name, StepResult, ms, cached)
out_sigs, out_results = [], []
error = None                  # (idx, op, exception)
for i, (uid, op, kwargs, slot) in enumerate(steps):
    if i < common:
        res, ms = cache["results"][i]
        cached = True
    else:
        t0 = time.perf_counter()
        try:
            res = unpack_result(op.apply(cur.copy(), **kwargs))
        except Exception as e:      # noqa: BLE001  单步失败不应崩掉整个 app
            error = (i, op, e)
            slot.error(f"执行失败：{e}")
            break
        ms = (time.perf_counter() - t0) * 1000
        cached = False
    cur = res.output
    rows.append((op.name_cn, res, ms, cached))
    out_sigs.append(new_sigs[i])
    out_results.append((res, ms))
    slot.caption(f"⏱ {ms:.1f} ms{' · 缓存' if cached else ''}")

# 只缓存本轮成功执行到的前缀
st.session_state.cache = {"input_sig": input_sig, "sigs": out_sigs, "results": out_results}

# 最终输出图
if rows:
    final = rows[-1][1]
    col2.image(to_display(final.output, final.channels), use_container_width=True)
if error is not None:
    i, op, e = error
    st.error(f"⛔ 第 {i + 1} 步「{op.name_cn}」执行失败：{e}　（下方展示最后一个成功步骤的输出）")

# ---------------- 逐算子耗时 + 逐步详情 ----------------
st.divider()
left, right = st.columns([1, 1])
with left:
    st.subheader("⏱️ 逐算子耗时")
    st.table([{"步骤": f"{i + 1}. {name}", "耗时(ms)": round(ms, 2),
               "缓存": "✓" if cached else ""} for i, (name, _, ms, cached) in enumerate(rows)])
    st.metric("总耗时（不含缓存命中步）",
              f"{sum(ms for _, _, ms, cached in rows if not cached):.2f} ms")
with right:
    st.subheader("🔎 逐步详情")
    if st.checkbox("展开每一步输出", value=False):
        for i, (name, res, ms, cached) in enumerate(rows):
            with st.expander(f"{i + 1}. {name}", expanded=False):
                st.image(to_display(res.output, res.channels), use_container_width=True)
                if res.debug_info:
                    st.caption("debug_info")
                    st.json(res.debug_info, expanded=False)
                for k, arr in res.aux_images.items():           # gx/gy/未选中的 mask 等中间产物
                    st.caption(f"aux · {k}")
                    st.image(to_u8(arr), use_container_width=True)
                for k, tbl in res.tables.items():                # 连通域统计等 list[dict]
                    st.caption(f"{k}（{len(tbl)} 项）")
                    if tbl:
                        st.dataframe(tbl, use_container_width=True)
