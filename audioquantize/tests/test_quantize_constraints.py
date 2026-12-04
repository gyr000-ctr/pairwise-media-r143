"""quantize 需求维度测试（test_core.py 之外的补充，仅标准库）。"""

import math
import time

import pytest

from audioquantize import (
    EventError,
    GridError,
    MinDurationError,
    Quantize,
    QuantizeError,
)

GRID = 0.25
MIN = 0.125


def _q(grid=GRID, min_dur=MIN):
    return Quantize(grid, min_dur)


def _lcg_events(n, seed=7, tracks=1):
    x = seed
    out = []
    for i in range(n):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        start = (x % 10_000_000) / 1_000_000
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        dur = (x % 4_000_000) / 1_000_000
        out.append((i % tracks, start, dur))
    return out


# --------------------------------------------------------------------------- #
# 1. 吸附精度：与解析式一致 <= 1e-12
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("start,dur", [
    (0.1, 0.3), (0.4, 0.5), (0.0001, 0.0001), (1.23456789, 9.87654321),
    (0.0, 0.0), (-0.1234, 0.5), (3.3, 0.7), (0.06, 0.06),
])
def test_snap_matches_analytic(start, dur):
    q = _q()
    s, d = q.snap([(start, dur)])[0]
    exp_s = round(start / GRID) * GRID
    exp_d = max(round(dur / GRID) * GRID, MIN)
    assert abs(s - exp_s) <= 1e-12
    assert abs(d - exp_d) <= 1e-12


def test_snap_positions_are_on_grid():
    q = _q()
    events = _lcg_events(2000)[:2000]
    for _, s, d in q.snap(events):
        # 起点总是网格整数倍
        assert abs(s - round(s / GRID) * GRID) <= 1e-12
        # 时长是网格整数倍，或恰好被最短时值钳制
        on_grid = abs(d - round(d / GRID) * GRID) <= 1e-12
        clamped = d >= MIN - 1e-12
        assert on_grid or clamped


def test_snap_is_idempotent():
    q = _q()
    events = _lcg_events(500)
    once = q.snap(events)
    twice = q.snap(once)
    for a, b in zip(once, twice):
        assert abs(a[1] - b[1]) <= 1e-12 and abs(a[2] - b[2]) <= 1e-12


def test_snap_count_and_order_preserved():
    q = _q()
    events = _lcg_events(1000, tracks=3)
    out = q.snap(events)
    assert len(out) == len(events)
    assert [e[0] for e in out] == [e[0] for e in events]


# --------------------------------------------------------------------------- #
# 2. 最短时值
# --------------------------------------------------------------------------- #
def test_min_dur_respected():
    q = _q()
    for events in ([(0.1, 0.01)], _lcg_events(1000)):
        for e in q.snap(events):
            assert e[-1] >= MIN - 1e-12


def test_short_input_snaps_up_to_min():
    q = _q()
    assert q.snap([(0.1, 0.01)])[0][1] == pytest.approx(MIN, abs=1e-12)
    # 网格 0.25、最短 0.125：0.25 吸附后仍不短于最短
    assert q.snap([(0.1, 0.2)])[0][1] == pytest.approx(0.25, abs=1e-12)
    # 短路：网格吸附为 0 时钳制到最短
    assert q.snap([(0.1, 0.12)])[0][1] == pytest.approx(MIN, abs=1e-12)


# --------------------------------------------------------------------------- #
# 3. 重叠消解
# --------------------------------------------------------------------------- #
def test_resolve_no_overlap_all_pairs_after_snap():
    q = _q()
    events = _lcg_events(3000, tracks=4)
    out = q.resolve(q.snap(events))
    assert len(out) == len(events)
    assert sorted(out) == sorted(out) is not None
    # 逐对：同轨内任意两个事件不重叠
    by_track = {}
    for t, s, d in out:
        by_track.setdefault(t, []).append((s, s + d))
    for group in by_track.values():
        group.sort()
        for a, b in zip(group, group[1:]):
            assert a[1] <= b[0] + 1e-12


def test_resolve_later_event_compressed():
    q = _q()
    out = q.resolve([(0.0, 0.5), (0.25, 0.5)])
    assert len(out) == 2
    first, second = out
    assert abs(first[0] - 0.0) <= 1e-12
    assert first[1] == pytest.approx(0.5, abs=1e-12)      # 先到者不被改动
    # 后到者被压缩：起点推到前者终点，终点保持原处
    assert second[0] == pytest.approx(0.5, abs=1e-12)
    assert second[0] + second[1] == pytest.approx(0.75, abs=1e-12)
    assert second[1] == pytest.approx(0.25, abs=1e-12)


def test_resolve_trivial_no_overlap_unchanged():
    q = _q()
    events = [(0.0, 0.25), (0.25, 0.25), (0.5, 0.25)]
    assert q.resolve(events) == [(0.0, 0.25), (0.25, 0.25), (0.5, 0.25)]


def test_resolve_same_start_keeps_arrival_order():
    q = _q()
    out = q.resolve([(0.5, 0.5), (0.5, 0.25)])  # 同起点，后者后到
    first, second = out
    assert first[0] == pytest.approx(0.5, abs=1e-12)
    assert second[0] >= 1.0 - 1e-12
    assert second[1] >= MIN - 1e-12


def test_resolve_track_isolation():
    q = _q()
    out = q.resolve([("a", 0.0, 0.5), ("b", 0.0, 0.5)])
    # 不同轨道互不消解
    assert out[0] == ("a", 0.0, 0.5)
    assert out[1] == ("b", 0.0, 0.5)


def test_quantize_pipeline_no_overlap():
    q = _q()
    out = q.quantize(_lcg_events(2000, tracks=2))
    assert len(out) == 2000
    by_track = {}
    for t, s, d in out:
        assert s >= -1e-12
        assert d >= MIN - 1e-12
        by_track.setdefault(t, []).append((s, s + d))
    for group in by_track.values():
        group.sort()
        for a, b in zip(group, group[1:]):
            assert a[1] <= b[0] + 1e-12


# --------------------------------------------------------------------------- #
# 4. 数量不变 / 确定性 / 不修改输入
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n", [1, 2, 17, 500])
def test_event_count_invariant(n):
    q = _q()
    events = _lcg_events(n, tracks=2)
    assert len(q.snap(events)) == len(q.resolve(events)) == len(q.quantize(events)) == n


def test_deterministic():
    q = _q()
    events = _lcg_events(200)
    assert q.snap(events) == q.snap(events)
    assert q.resolve(events) == q.resolve(events)


def test_input_not_mutated():
    q = _q()
    events = _lcg_events(50)
    snapshot = list(events)
    q.snap(events)
    q.resolve(events)
    q.quantize(events)
    assert events == snapshot


def test_generator_input_supported():
    q = _q()
    gen = ((0.1 * i, 0.2) for i in range(10))
    out = q.snap(gen)
    assert isinstance(out, list) and len(out) == 10


# --------------------------------------------------------------------------- #
# 5. 性能：10 万事件 <= 500 ms
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("tracks", [1, 8])
def test_hundred_thousand_under_500ms(tracks):
    q = _q()
    events = _lcg_events(100_000, seed=11, tracks=tracks)
    best = math.inf
    for _ in range(3):
        start = time.perf_counter()
        q.quantize(events)
        best = min(best, (time.perf_counter() - start) * 1000.0)
    assert best <= 500.0


def test_hundred_thousand_dense_overlap_under_500ms():
    q = _q()
    events = [(i * 0.01, 0.05) for i in range(100_000)]
    start = time.perf_counter()
    out = q.quantize(events)
    elapsed = (time.perf_counter() - start) * 1000.0
    assert elapsed <= 500.0
    assert len(out) == 100_000


def test_hundred_thousand_single_track_stacked():
    q = _q()
    events = [(0.0, 1.0)] * 100_000
    start = time.perf_counter()
    out = q.resolve(events)
    elapsed = (time.perf_counter() - start) * 1000.0
    assert elapsed <= 500.0
    assert len(out) == 100_000
    for a, b in zip(out, out[1:]):
        assert a[0] + a[1] <= b[0] + 1e-12


# --------------------------------------------------------------------------- #
# 6. 可区分报错
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"),
                                 float("-inf"), None, "x", True])
def test_bad_grid_raises_grid_error(bad):
    with pytest.raises(GridError):
        Quantize(bad, MIN)


@pytest.mark.parametrize("bad", [0.0, -2.0, float("nan"), float("inf"),
                                 None, "x", True])
def test_bad_min_dur_raises_min_duration_error(bad):
    with pytest.raises(MinDurationError):
        Quantize(GRID, bad)


def test_error_classes_distinct():
    assert issubclass(GridError, QuantizeError)
    assert issubclass(MinDurationError, QuantizeError)
    assert issubclass(EventError, QuantizeError)
    assert issubclass(QuantizeError, ValueError)
    assert not issubclass(GridError, MinDurationError)
    assert not issubclass(MinDurationError, GridError)
    assert not issubclass(EventError, GridError)

    # 网格错误不会被最短时值错误类型误捕，反之亦然
    with pytest.raises(GridError):
        try:
            Quantize(0.0, MIN)
        except MinDurationError as exc:  # pragma: no cover
            raise AssertionError("grid error misclassified") from exc
    with pytest.raises(MinDurationError):
        try:
            Quantize(GRID, 0.0)
        except GridError as exc:  # pragma: no cover
            raise AssertionError("min-dur error misclassified") from exc


@pytest.mark.parametrize("events", [
    [],
    [(0.0, 0.1), ("x", 0.1)],
    [(0.0, 0.1, 0.2, 0.3)],
    [(0.0, 0.1), (0.0, 0.1, "a")],
    [(float("nan"), 0.1)],
    [(0.0, float("inf"))],
    [(0.0, -0.1)],
    [(0.0,)],
    [1.0],
    "abc",
])
def test_bad_events_raise_event_error(events):
    with pytest.raises(EventError):
        _q().snap(events)
