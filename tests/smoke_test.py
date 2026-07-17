"""冒烟测试：不依赖 Streamlit，验证 base.py 的返回值契约与前缀缓存基础设施。

跑法（任选其一，仓库根目录下）：
    python tests/smoke_test.py
    python -m pytest tests/smoke_test.py

覆盖：
  1) 遍历 REGISTRY 全部算子，以默认参数跑合成钢板图，过 unpack_result，断言 dtype/ndim。
  2) dict 返回契约：mask 优先级 / score_map-only / image+components / 无 ndarray 抛错。
  3) step_signature 幂等与失效（改标量、换 ndarray 参考帧、不含 uid）。
  4) common_prefix_len 三场景：追加 / 删中间 / 交换。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from operators.base import (  # noqa: E402
    REGISTRY, StepResult, unpack_result, to_u8, step_signature, common_prefix_len,
)
import operators  # noqa: F401,E402  触发所有算子注册


def make_steel_gray(h=128, w=128):
    """合成钢板灰度图：中灰底 + 一个亮方块 + 一个暗方块 + 轻噪声。"""
    rng = np.random.default_rng(0)
    img = np.full((h, w), 128, np.uint8)
    img[20:40, 20:40] = 230          # 亮缺陷
    img[80:100, 80:100] = 30         # 暗缺陷
    noise = rng.normal(0, 5, (h, w))
    return np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1) 全算子默认参数冒烟
# ---------------------------------------------------------------------------
def test_all_operators_default_params():
    img = make_steel_gray()
    for op_id, op in REGISTRY.items():
        kwargs = {p.key: p.default for p in op.params}
        # image 类参考帧参数默认 None，算子内部有回退分支，保持 None 即可
        ret = op.apply(img.copy(), **kwargs)
        res = unpack_result(ret)
        assert isinstance(res, StepResult), op_id
        assert res.output.dtype == np.uint8, f"{op_id} 输出非 uint8"
        assert res.output.ndim in (2, 3), f"{op_id} 输出维度异常: {res.output.ndim}"
    print(f"[OK] 全部 {len(REGISTRY)} 个算子默认参数过 unpack_result")


# ---------------------------------------------------------------------------
# 2) dict 返回契约
# ---------------------------------------------------------------------------
def test_dict_mask_priority():
    mask = np.zeros((10, 10), bool)
    mask[2:5, 2:5] = True
    score = np.random.rand(10, 10).astype(np.float32)
    res = unpack_result({"mask": mask, "score_map": score, "debug_info": {"thr": 137}})
    # mask 优先当下游输出，且转 0/255
    assert res.output.dtype == np.uint8
    assert set(np.unique(res.output)).issubset({0, 255})
    assert res.channels == "gray"
    assert res.debug_info["thr"] == 137
    assert "score_map" in res.aux_images        # 未被选中的 score_map 进 aux
    print("[OK] dict: mask 优先级 + debug_info + aux 归位")


def test_dict_score_map_only():
    score = (np.arange(100).reshape(10, 10)).astype(np.float32)
    res = unpack_result({"score_map": score})    # threshold=None 场景，只有 score_map
    assert res.output.dtype == np.uint8
    assert res.output.max() == 255 and res.output.min() == 0   # min-max 归一化
    assert "score_map_min" in res.debug_info and "score_map_max" in res.debug_info
    print("[OK] dict: score_map-only 归一化 + min/max 进 debug")


def test_dict_image_and_components():
    rgb = np.zeros((10, 10, 3), np.uint8)
    rgb[..., 0] = 255                            # 纯红（RGB）
    comps = [{"label": 1, "area": 9.0, "bbox": [2, 2, 3, 3]}]
    res = unpack_result({"image": rgb, "components": comps})
    assert res.channels == "rgb"                 # dict 彩图按 RGB
    assert np.array_equal(res.output, rgb)       # uint8 彩图直通不动
    assert res.tables["components"] == comps
    print("[OK] dict: image=RGB 直通 + components 进 tables")


def test_dict_no_ndarray_raises():
    try:
        unpack_result({"debug_info": {"x": 1}, "components": []})
    except ValueError:
        print("[OK] dict: 无 ndarray 抛 ValueError")
        return
    raise AssertionError("无 ndarray 的 dict 应抛 ValueError")


def test_ndarray_passthrough():
    gray = np.zeros((8, 8), np.uint8)
    assert unpack_result(gray).channels == "gray"
    bgr = np.zeros((8, 8, 3), np.uint8)
    assert unpack_result(bgr).channels == "bgr"  # ndarray 彩图按 BGR
    print("[OK] ndarray 直通：灰度=gray / 彩图=bgr")


def test_to_u8():
    assert to_u8(np.array([True, False])).tolist() == [255, 0]
    assert to_u8(np.array([0.0, 0.5, 1.0])).tolist() == [0, 127, 255]
    assert to_u8(np.array([[10, 20]], np.uint8)).dtype == np.uint8
    print("[OK] to_u8：bool/0-1/uint8 三路")


# ---------------------------------------------------------------------------
# 3) step_signature
# ---------------------------------------------------------------------------
def test_signature_idempotent_and_invalidation():
    s1 = step_signature("otsu", {"mode": "Otsu 自动", "thresh": 128, "invert": False})
    s2 = step_signature("otsu", {"invert": False, "thresh": 128, "mode": "Otsu 自动"})
    assert s1 == s2, "同 kwargs 应幂等（与键序无关）"

    s3 = step_signature("otsu", {"mode": "Otsu 自动", "thresh": 130, "invert": False})
    assert s1 != s3, "改标量应改变签名"

    # 换 ndarray 参考帧
    ref_a = np.zeros((4, 4), np.uint8)
    ref_b = np.ones((4, 4), np.uint8)
    assert step_signature("dark", {"dark_ref": ref_a}) != step_signature("dark", {"dark_ref": ref_b})

    # 1 vs 1.0 不能误判相等
    assert step_signature("x", {"k": 1}) != step_signature("x", {"k": 1.0})

    # 签名不含 uid：不同 uid、相同 op_id/kwargs → 签名一致（本函数根本不吃 uid，等价验证）
    print("[OK] step_signature：幂等 / 标量·ndarray 失效 / 1≠1.0")


# ---------------------------------------------------------------------------
# 4) common_prefix_len
# ---------------------------------------------------------------------------
def test_common_prefix_len():
    base = ["a", "b", "c"]
    assert common_prefix_len(base, ["a", "b", "c", "d"]) == 3     # 尾部追加 → 全前缀命中
    assert common_prefix_len(base, ["a", "c"]) == 1               # 删中间 b → 从第 2 步起失效
    assert common_prefix_len(base, ["b", "a", "c"]) == 0          # 交换首两步 → 全失效
    assert common_prefix_len(base, base) == 3                     # 无变化
    print("[OK] common_prefix_len：追加/删中/交换/无变化")


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
    print(f"\n全部 {len(fns)} 项冒烟测试通过 ✅")


if __name__ == "__main__":
    _run_all()
