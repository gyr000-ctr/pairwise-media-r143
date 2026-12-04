"""题面可测约束的回归测试（仅标准库）。

覆盖：
  * 网格周期与约束最小二乘解析式一致且相对误差 <= 1e-9
  * 拍点对齐到网格；逐迭代 SSE 单调不增
  * 相位锁定到最强拍点（最强拍点精确落在网格线上）
  * 减半/倍频候选可区分，综合拟合残差最小者胜出
  * 100 万样本 <= 900 ms
  * 非法 BPM 区间 (BpmRangeError) 与非法采样率 (SampleRateError) 可区分
"""

import math
import time

import pytest

import audiobpmgrid
from audiobpmgrid import BpmGrid, BpmRangeError, SampleRateError, SignalError


def _pulse(n, period, width=4, amp=1.0, phase=0):
    return [amp if (i - phase) % period < width else 0.0 for i in range(n)]


def _lcg(n, seed=12345):
    x = seed
    out = []
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        out.append(x / 0x7FFFFFFF - 0.5)
    return out


# --------------------------------------------------------------------------- #
# 1. 最小二乘周期网格：周期精度与解析式
# --------------------------------------------------------------------------- #
def test_period_matches_true_and_analytic_ls():
    g = BpmGrid(60.0, 200.0)
    r = g.analyze(_pulse(8192, 512))

    assert r.period == pytest.approx(512.0, rel=1e-9)
    assert r.bpm == pytest.approx(60000.0 / 512.0, rel=1e-9)

    # 独立重算相位钉住的约束最小二乘解析式 T = Σk·d / Σk²
    bstar = r.strongest
    ks = [round((b - bstar) / r.period) for b in r.beats]
    t_analytic = sum(k * (b - bstar) for b, k in zip(r.beats, ks)) / sum(
        k * k for k in ks
    )
    assert abs(t_analytic - r.period) / r.period <= 1e-9


def test_jittered_signal_still_analytic():
    sig = [0.0] * 7000
    for i in range(16):
        jitter = (7 if i % 3 == 0 else (-3 if i % 3 == 1 else 0))
        for w in range(4):
            sig[i * 400 + jitter + w] = 1.0
    r = BpmGrid(60.0, 200.0).analyze(sig)
    bstar = r.strongest
    ks = [round((b - bstar) / r.period) for b in r.beats]
    t_analytic = sum(k * (b - bstar) for b, k in zip(r.beats, ks)) / sum(
        k * k for k in ks
    )
    assert abs(t_analytic - r.period) / r.period <= 1e-9


def test_beats_align_to_grid():
    r = BpmGrid(60.0, 200.0).analyze(_pulse(8192, 512))
    for beat in r.beats:
        nearest = min(abs(beat - line) for line in r.grid)
        assert nearest <= r.period / 2.0 + 1e-9
    assert r.grid == sorted(r.grid)
    assert all(abs(r.grid[i + 1] - r.grid[i] - r.period) < 1e-9
               for i in range(len(r.grid) - 1))


# --------------------------------------------------------------------------- #
# 2. 逐迭代残差单调不增
# --------------------------------------------------------------------------- #
def test_iteration_sse_monotone_nonincreasing():
    g = BpmGrid(60.0, 200.0)
    for sig in (_pulse(8192, 512), _lcg(20000)):
        try:
            r = g.analyze(sig)
        except SignalError:
            continue
        history = r.iterations
        assert len(history) >= 2
        for prev, nxt in zip(history, history[1:]):
            assert nxt <= prev + 1e-12


def test_noiseless_fit_residual_near_zero():
    r = BpmGrid(60.0, 200.0).analyze(_pulse(8192, 512))
    assert r.score <= 1e-20
    assert r.residual <= 1e-9


# --------------------------------------------------------------------------- #
# 3. 相位锁定到最强拍点
# --------------------------------------------------------------------------- #
def test_phase_locked_to_strongest_beat():
    sig = [0.0] * 8192
    for i in range(16):
        amp = 5.0 if i == 5 else 1.0
        for w in range(4):
            sig[137 + i * 512 + w] = amp
    r = BpmGrid(60.0, 200.0).analyze(sig)

    assert abs(r.strongest - (137 + 5 * 512)) < 4
    # 最强拍点必须精确（零误差）落在某条网格线上
    assert any(r.strongest == line for line in r.grid)
    assert 0.0 <= r.phase < r.period
    assert math.fmod(r.strongest, r.period) == pytest.approx(r.phase, abs=1e-9)


# --------------------------------------------------------------------------- #
# 4. 减半 / 倍频可区分，残差小者胜
# --------------------------------------------------------------------------- #
def test_octave_candidates_distinguishable_and_scored():
    g = BpmGrid(25.0, 250.0)
    r = g.analyze(_pulse(8192, 512))
    scores = {factor: score for factor, _, _, score in r.candidates}
    assert set(scores) == {0.5, 1.0, 2.0}
    # 选中者综合拟合残差最小
    assert r.score == min(scores.values())
    # 等距脉冲上基准周期胜出，半频（缺支撑线）与倍频（指派残差）均更差
    assert scores[1.0] < scores[0.5]
    assert scores[1.0] < scores[2.0]


def test_half_tempo_wins_when_every_other_pulse_missing():
    sparse = [0.0] * 8192
    for i in range(8):
        for w in range(4):
            sparse[i * 1024 + w] = 1.0
    r = BpmGrid(25.0, 250.0).analyze(sparse)
    scores = {factor: score for factor, _, _, score in r.candidates}

    assert r.period == pytest.approx(1024.0, rel=1e-9)
    assert scores[1.0] == min(scores.values())
    assert scores[0.5] > scores[1.0]   # T/2 网格存在无拍支撑线，可区分且更差


def test_true_tempo_beats_double_octave_on_accent_pattern():
    alt = [0.0] * 8192
    for i in range(16):
        amp = 3.0 if i % 2 == 0 else 1.0
        for w in range(4):
            alt[i * 512 + w] = amp
    r = BpmGrid(25.0, 250.0).analyze(alt)
    scores = {factor: score for factor, _, _, score in r.candidates}

    assert r.period == pytest.approx(512.0, rel=1e-9)
    assert scores[1.0] < scores[2.0]


def test_octave_only_candidate_recovers_when_base_out_of_range():
    sig = _pulse(8192, 512)  # 基准 117.2 BPM
    # 只允许倍频区间 -> 回到 256 样本周期
    r = BpmGrid(150.0, 300.0).analyze(sig)
    assert r.period == pytest.approx(256.0, rel=1e-9)
    # 只允许半频区间 -> 回到 1024 样本周期
    r2 = BpmGrid(40.0, 100.0).analyze(sig)
    assert r2.period == pytest.approx(1024.0, rel=1e-9)
    # 无任何候选落在区间内
    with pytest.raises(SignalError):
        BpmGrid(300.0, 400.0).analyze(sig)


# --------------------------------------------------------------------------- #
# 5. 性能：100 万样本 <= 900 ms
# --------------------------------------------------------------------------- #
def test_one_million_samples_under_900ms():
    g = BpmGrid(60.0, 200.0)
    sig = _pulse(1_000_000, 512)
    start = time.perf_counter()
    r = g.analyze(sig)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert elapsed_ms <= 900.0
    assert r.period == pytest.approx(512.0, rel=1e-9)


def test_one_million_noise_under_900ms():
    sig = _lcg(1_000_000, seed=42)
    start = time.perf_counter()
    try:
        BpmGrid(60.0, 200.0).analyze(sig)
    except SignalError:
        pass
    assert (time.perf_counter() - start) * 1000.0 <= 900.0


# --------------------------------------------------------------------------- #
# 6. 非法 BPM 区间与非法采样率可区分报错
# --------------------------------------------------------------------------- #
def test_bad_bpm_range_raises_range_error():
    with pytest.raises(BpmRangeError):
        BpmGrid(0.0, 200.0)
    with pytest.raises(BpmRangeError):
        BpmGrid(200.0, 60.0)
    with pytest.raises(BpmRangeError):
        BpmGrid(float("nan"), 200.0)


def test_bad_sample_rate_raises_sample_rate_error():
    with pytest.raises(SampleRateError):
        BpmGrid(60.0, 200.0, sample_rate=0.0)
    with pytest.raises(SampleRateError):
        BpmGrid(60.0, 200.0).analyze((-44100.0, _pulse(4096, 512)))
    with pytest.raises(SampleRateError):
        BpmGrid(60.0, 200.0).analyze((float("inf"), _pulse(4096, 512)))


def test_error_classes_are_distinct_value_errors():
    assert issubclass(BpmRangeError, ValueError)
    assert issubclass(SampleRateError, ValueError)
    assert not issubclass(BpmRangeError, SampleRateError)
    assert not issubclass(SampleRateError, BpmRangeError)
    # 采样率错误不能被 BPM 区间错误类型捕获
    with pytest.raises(SampleRateError):
        try:
            BpmGrid(60.0, 200.0).analyze((0.0, _pulse(4096, 512)))
        except BpmRangeError as exc:  # pragma: no cover - 不应走到这里
            raise AssertionError("rate error misclassified as range error") from exc


def test_bad_signal_raises_signal_error():
    g = BpmGrid(60.0, 200.0)
    with pytest.raises(SignalError):
        g.beats([])
    with pytest.raises(SignalError):
        g.beats([float("nan")])
    with pytest.raises(SignalError):
        g.beats([float("inf"), 0.0])
    with pytest.raises(SignalError):
        g.analyze([0.0] * 4096)          # 静默
    with pytest.raises(SignalError):
        g.analyze([0.7] * 4096)         # 恒定直流
    assert issubclass(SignalError, ValueError)


# --------------------------------------------------------------------------- #
# 7. 确定性、类型与不修改输入
# --------------------------------------------------------------------------- #
def test_deterministic_and_types():
    g = BpmGrid(60.0, 200.0)
    sig = _pulse(4096, 512)
    assert g.beats(sig) == g.beats(sig)
    assert g.grid(sig) == g.grid(sig)
    assert isinstance(g.bpm(sig), float)
    assert isinstance(g.phase(sig), float)
    assert isinstance(g.residual(sig), float)
    assert all(isinstance(x, float) for x in g.grid(sig))
    assert all(isinstance(x, float) for x in g.beats(sig))


def test_input_not_mutated_and_generator_supported():
    g = BpmGrid(60.0, 200.0)
    sig = _pulse(4096, 512)
    snapshot = list(sig)
    g.analyze(sig)
    assert sig == snapshot

    gen = (1.0 if i % 512 < 4 else 0.0 for i in range(4096))
    assert g.bpm(gen) == pytest.approx(60000.0 / 512.0, rel=1e-9)


def test_tuple_sample_rate_gives_real_world_bpm():
    rate = 48000.0
    sig = _pulse(96000, 24000)   # 每秒 2 拍 = 120 BPM
    r = BpmGrid(60.0, 200.0).analyze((rate, sig))
    assert r.bpm == pytest.approx(120.0, abs=1e-9)
    assert r.sample_rate == rate
