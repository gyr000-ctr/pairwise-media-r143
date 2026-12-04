"""audioswing 硬化约束的可执行验收（仅依赖标准库 + pytest）。

覆盖题面全部可测约束：
八分/十六分细分、奇数偏移/偶数不动(<=1e-12)、曲线可配且单调、
ratio=0.5 直拍、力度联动单调、apply 顺序与逐事件不越界、
10 万事件 <=500 ms、非法 grid/ratio 可区分报错、仅标准库。
"""

import math
import os
import re
import sys
import time

import pytest

import audioswing
from audioswing import (
    Swing,
    SwingError,
    InvalidGridError,
    InvalidRatioError,
    InvalidCurveError,
    InvalidEventsError,
    GRID_EIGHTH,
    GRID_SIXTEENTH,
    CURVE_PRESETS,
)


# ---------------------------------------------------------------- 网格

@pytest.mark.parametrize("grid", [GRID_EIGHTH, GRID_SIXTEENTH])
def test_even_subdivisions_never_move(grid):
    sw = Swing(grid, 0.66)
    for i in range(0, 1001, 2):
        assert sw.position(i) == i * grid  # 二进制网格下逐位相等
        assert abs(sw.position(i) - i * grid) <= 1e-12


@pytest.mark.parametrize("grid", [GRID_EIGHTH, GRID_SIXTEENTH])
def test_odd_subdivisions_follow_analytic_formula(grid):
    ratio = 0.66
    sw = Swing(grid, ratio)
    shift = (2.0 * ratio - 1.0) * grid
    for i in range(1, 1000, 2):
        assert abs(sw.position(i) - (i * grid + shift)) <= 1e-12
        assert sw.position(i) != i * grid  # 奇数确实偏移


def test_public_anchors():
    assert abs(Swing(0.5, 0.5).position(1) - 0.5) < 1e-9
    assert abs(Swing(0.5, 0.66).position(2) - 1.0) < 1e-12
    assert isinstance(Swing(0.5, 0.66).position(1), float)
    assert isinstance(Swing(0.5, 0.66).position(3), float)


@pytest.mark.parametrize("grid", [0.5, 0.25, 0.3, 1.0])
@pytest.mark.parametrize("curve", [None, "linear", "cubic", "smooth", "sine",
                                   lambda x: x * x, math.sqrt])
def test_ratio_half_is_straight_under_any_curve(grid, curve):
    sw = Swing(grid, 0.5, curve=curve)
    for i in range(-50, 100):
        assert abs(sw.position(i) - i * grid) <= 1e-12


def test_position_monotone_in_index():
    sw = Swing(0.25, 0.66)
    seq = [sw.position(i) for i in range(-20, 201)]
    assert all(seq[j + 1] >= seq[j] - 1e-12 for j in range(len(seq) - 1))


# ---------------------------------------------------------------- 曲线

@pytest.mark.parametrize("name", sorted(CURVE_PRESETS))
def test_preset_curves_monotone_and_anchor(name):
    fn = CURVE_PRESETS[name]
    ys = [fn(j / 200.0) for j in range(201)]
    assert all(ys[j + 1] + 1e-12 >= ys[j] for j in range(200))
    p1 = [Swing(0.5, r, curve=name).position(1)
          for r in [0.5 + 0.5 * k / 40 for k in range(41)]]
    assert all(p1[j + 1] >= p1[j] - 1e-12 for j in range(40))
    assert abs(p1[0] - 0.5) < 1e-12  # r=0.5 永远直拍


def test_custom_curve_is_used():
    linear = Swing(0.5, 0.66)
    cubic = Swing(0.5, 0.66, curve=lambda x: x ** 3)
    assert abs(cubic.position(1) - linear.position(1)) > 1e-6
    # 偶数锚点不受曲线影响
    sw = Swing(0.25, 0.9, curve=lambda x: x * x)
    assert all(sw.position(i) == i * 0.25 for i in range(0, 200, 2))


@pytest.mark.parametrize("bad", [
    lambda x: x * (1 - x),   # 驼峰，非单调
    lambda x: -x,            # 递减
    42,                       # 非法类型
    "not_a_curve",            # 未知名称
    lambda x: float("nan"),   # 非有限输出
])
def test_non_monotone_or_invalid_curve_rejected(bad):
    with pytest.raises(InvalidCurveError):
        Swing(0.5, 0.66, curve=bad)


# ---------------------------------------------------------------- 力度

def test_velocity_monotone_in_input():
    sw = Swing(0.5, 0.66)
    vs = [sw.velocity(v) for v in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]]
    assert all(vs[j + 1] >= vs[j] for j in range(len(vs) - 1))
    assert isinstance(sw.velocity(0.5), float)
    assert isinstance(sw.velocity(0.25), float)


@pytest.mark.parametrize("v", [0.25, 0.5, 1.0])
def test_velocity_links_monotonically_to_swing(v):
    outs = [Swing(0.5, r).velocity(v)
            for r in [0.5, 0.55, 0.6, 0.66, 0.75, 0.9, 1.0]]
    assert all(outs[j + 1] >= outs[j] - 1e-15 for j in range(len(outs) - 1))
    assert abs(Swing(0.5, 0.5).velocity(v) - v) < 1e-15  # 直拍恒等
    assert Swing(0.5, 1.0).velocity(v) > v                 # 满摇摆有联动


def test_apply_wires_velocity_link():
    out = Swing(0.5, 0.66).apply([(0.0, 1.0)])
    assert abs(out[0][1] - 1.0 * (1.0 + 0.2 * 0.32)) < 1e-12
    straight = Swing(0.5, 0.5).apply([(0.0, 1.0), (0.5, 0.5)])
    assert straight == [(0.0, 1.0), (0.5, 0.5)]


# ---------------------------------------------------------------- apply

def test_apply_order_and_per_event_bounds():
    g = 0.25
    events = [(i * g, (i * 37 % 100) / 100.0) for i in range(2000)]
    out = Swing(g, 0.66).apply(events)
    assert len(out) == len(events)
    assert all(isinstance(e, tuple) and isinstance(e[0], float)
               and isinstance(e[1], float) for e in out)
    times = [e[0] for e in out]
    # 顺序保持
    assert all(times[j + 1] >= times[j] - 1e-12 for j in range(len(times) - 1))
    # 逐事件不越界：奇数点在相邻偶数锚点区间内，偶数点不动
    for src, got in zip(events, out):
        idx = int(math.floor(src[0] / g + 0.5))
        if idx % 2 == 0:
            assert abs(got[0] - idx * g) <= 1e-12
        else:
            assert (idx - 1) * g - 1e-12 <= got[0] <= (idx + 1) * g + 1e-12
    horizon = (math.ceil((len(events) - 1) / 2) * 2) * g
    assert all(0.0 - 1e-12 <= t <= horizon + 1e-9 for t in times)


def test_apply_matches_position_for_aligned_events():
    sw = Swing(0.5, 0.7, curve="smooth")
    events = [(i * 0.5, 0.8) for i in range(500)]
    out = sw.apply(events)
    assert all(abs(out[i][0] - sw.position(i)) <= 1e-12 for i in range(500))


def test_apply_deterministic_and_non_mutating():
    events = [(i * 0.25, 0.5) for i in range(500)]
    snapshot = list(events)
    sw = Swing(0.25, 0.66)
    assert sw.apply(events) == sw.apply(events)
    assert events == snapshot
    assert sw.apply(events) is not events


def test_apply_preserves_input_order_even_if_unsorted():
    out = Swing(0.5, 0.66).apply([(0.5, 0.5), (0.0, 1.0), (1.0, 0.2)])
    assert [round(e[0], 6) for e in out] == [0.66, 0.0, 1.0]


@pytest.mark.parametrize("bad", [
    [],
    [(float("nan"), 1.0)],
    [(1.0, float("inf"))],
    [(float("inf"), 1.0)],
    [(1.0,)],
    [(1.0, 0.5, 0.3)],
    "not-a-list",
    [("x", 1.0)],
])
def test_apply_rejects_invalid_events(bad):
    with pytest.raises(ValueError):
        Swing(0.5, 0.66).apply(bad)


def test_public_smoke_cases():
    assert isinstance(Swing(0.5, 0.66).apply([(0.0, 1.0), (0.5, 0.5)]), list)
    assert isinstance(Swing(0.5, 0.66).apply([(0.0, 1.0)])[0][0], float)
    assert (Swing(0.5, 0.66).apply([(0.0, 1.0)])
            == Swing(0.5, 0.66).apply([(0.0, 1.0)]))
    with pytest.raises(ValueError):
        Swing(0.5, 0.66).apply([])
    with pytest.raises(ValueError):
        Swing(0.5, 0.66).apply([(float("nan"), 1.0)])


# ---------------------------------------------------------------- 报错区分

def test_grid_and_ratio_errors_are_distinguishable():
    with pytest.raises(InvalidGridError):
        Swing(0.0, 0.66)
    with pytest.raises(InvalidGridError):
        Swing(-0.5, 0.66)
    with pytest.raises(InvalidGridError):
        Swing(float("nan"), 0.66)
    with pytest.raises(InvalidRatioError):
        Swing(0.5, 1.5)
    with pytest.raises(InvalidRatioError):
        Swing(0.5, -0.1)
    with pytest.raises(InvalidRatioError):
        Swing(0.5, float("nan"))
    assert not issubclass(InvalidGridError, InvalidRatioError)
    assert issubclass(InvalidGridError, ValueError)
    assert issubclass(InvalidRatioError, SwingError)
    assert issubclass(SwingError, ValueError)


# ---------------------------------------------------------------- 性能 / 依赖

def test_100k_events_under_500ms():
    n = 100_000
    events = [(i * 0.25, 0.5 + 0.5 * ((i * 1103515245 & 0x7FFFFFFF) / 0x7FFFFFFF))
              for i in range(n)]
    sw = Swing(0.25, 0.66, curve="smooth")
    sw.apply(events[:1000])  # warmup
    best = min(_time_apply(sw, events) for _ in range(3))
    assert best < 0.5, "100k events took %.1f ms" % (best * 1000)


def _time_apply(sw, events):
    t0 = time.perf_counter()
    result = sw.apply(events)
    dt = time.perf_counter() - t0
    assert len(result) == len(events)
    return dt


def test_stdlib_only():
    core = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "audioswing", "core.py")
    text = open(core, encoding="utf-8").read()
    mods = re.findall(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", text, re.M)
    for a, b in mods:
        top = (a or b).split(".")[0]
        assert top in sys.stdlib_module_names, "non-stdlib import: %s" % top
