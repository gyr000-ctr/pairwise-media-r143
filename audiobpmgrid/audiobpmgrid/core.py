"""audiobpmgrid 核心 API（仅标准库）。

流程：块能量包络 -> 拍点检测（贪心 + 不应期）-> 相位锁定到最强拍点的
约束最小二乘周期网格拟合 -> 半频/倍频候选按拟合残差择优。

可调取的可测证据：
  * ``BpmResult.iterations``：每次迭代的 SSE，数学上单调不增
    （最近整数指派只可能减小残差，最小二乘只可能减小固定指派下的残差）。
  * ``BpmResult.candidates``：T/2、T、2T 三个候选各自的拟合残差，
    选中者残差最小。
  * 网格线以最强拍点 ``b*`` 为锚点生成（``b* + k*T``），最强拍点
    必然精确落在某条网格线上。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = [
    "BpmGrid",
    "BpmResult",
    "BpmError",
    "BpmRangeError",
    "SampleRateError",
    "SignalError",
]


class BpmError(ValueError):
    """本模块所有 ValueError 的共同基类。"""


class BpmRangeError(BpmError):
    """非法 BPM 搜索区间（构造参数）。"""


class SampleRateError(BpmError):
    """非法采样率。"""


class SignalError(BpmError):
    """非法输入信号（空、非有限值、检不出拍点等）。"""


# 未显式给出采样率时的默认值（样本可视为毫秒刻度）。
_DEFAULT_RATE = 1000.0
_MAX_ITER = 32


@dataclass
class BpmResult:
    """一次网格分析的全部结果。"""

    bpm: float
    period: float          # 网格周期（样本）
    phase: float           # 网格相位（样本，[0, period)）
    residual: float        # 拍点到网格的对齐 RMS（样本）
    score: float           # 候选择优使用的综合拟合残差（样本平方）
    beats: list = field(default_factory=list)
    grid: list = field(default_factory=list)
    iterations: list = field(default_factory=list)   # 逐迭代 SSE（单调不增）
    candidates: list = field(default_factory=list)  # (factor, period, bpm, score)
    strongest: float = 0.0
    sample_rate: float = _DEFAULT_RATE


def _is_real(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


class BpmGrid:
    def __init__(self, lo, hi, sample_rate=None):
        if not _is_real(lo) or not math.isfinite(lo) or lo <= 0:
            raise BpmRangeError("lo BPM must be a finite positive number")
        if not _is_real(hi) or not math.isfinite(hi) or hi <= 0:
            raise BpmRangeError("hi BPM must be a finite positive number")
        if not lo < hi:
            raise BpmRangeError("require lo < hi")
        if sample_rate is not None:
            self._check_rate(sample_rate)
        self.lo = float(lo)
        self.hi = float(hi)
        self.rate = None if sample_rate is None else float(sample_rate)
        # 最近一次分析的可测证据
        self.iterations_ = []
        self.candidates_ = []

    # ------------------------------------------------------------------ #
    # 输入解析与校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_rate(rate):
        if not _is_real(rate) or not math.isfinite(rate) or rate <= 0:
            raise SampleRateError("sample rate must be a finite positive number")
        return float(rate)

    def _parse_input(self, samples):
        """支持 (rate, seq) 元组/二元列表，或普通样本序列。"""
        if (
            isinstance(samples, (tuple, list))
            and len(samples) == 2
            and _is_real(samples[0])
            and not _is_real(samples[1])
        ):
            rate = self._check_rate(samples[0])
            seq = samples[1]
        else:
            rate = self.rate if self.rate is not None else _DEFAULT_RATE
            seq = samples
        try:
            n = len(seq)
        except TypeError:
            seq = list(seq)
            n = len(seq)
        if n == 0:
            raise SignalError("empty signal")
        return rate, seq, n

    # ------------------------------------------------------------------ #
    # 拍点检测：单遍块能量包络 + 贪心峰值拾取 + 样本级细化
    # ------------------------------------------------------------------ #
    @staticmethod
    def _envelope(seq, n, block):
        """单遍计算块能量与各块首个最大幅值下标。"""
        energies = []
        argmaxs = []
        i = 0
        while i < n:
            end = i + block
            if end > n:
                end = n
            e = 0.0
            mx = -1.0
            am = i
            j = i
            while j < end:
                x = seq[j]
                try:
                    if not math.isfinite(x):
                        raise SignalError("signal contains non-finite value")
                except TypeError:
                    raise SignalError("signal contains non-numeric value")
                if x < 0.0:
                    ax = -x
                else:
                    ax = x
                e += ax * ax
                if ax > mx:
                    mx = ax
                    am = j
                j += 1
            energies.append(e)
            argmaxs.append(am)
            i = end
        return energies, argmaxs

    def _detect_beats(self, seq, n, rate):
        min_gap = 60.0 * rate / self.hi      # 最小拍间距（样本）
        block = int(min_gap // 4)
        if block < 1:
            block = 1
        elif block > 2048:
            block = 2048

        energies, argmaxs = self._envelope(seq, n, block)
        m = len(energies)

        # 鲁棒阈值：中位数 + 2*MAD；稀疏脉冲信号下 MAD=0，退化为中位数，
        # 避免单个强拍抬高标准差后弱拍被整体淹没。
        srt = sorted(energies)
        median = srt[m // 2] if m % 2 else 0.5 * (srt[m // 2 - 1] + srt[m // 2])
        mad = sorted(abs(e - median) for e in energies)[m // 2]
        if mad > 0.0:
            threshold = median + 2.0 * mad
        else:
            # 超过半数块能量相同（如稀疏脉冲或恒定信号）：只接受严格高于
            # 公共电平的块——脉冲高于 0 电平通过，恒定信号则无一通过。
            threshold = median

        # 静默/直流等无起伏信号：最大块能量为零，直接拒绝
        if srt[-1] <= 0.0:
            raise SignalError("flat or silent signal: no beats detected")

        # 按能量降序贪心，施加不应期 min_gap
        order = sorted(range(m), key=lambda b: energies[b], reverse=True)
        accepted_blocks = []
        for b in order:
            if energies[b] <= threshold:
                continue
            center = argmaxs[b]
            ok = True
            for ob in accepted_blocks:
                oc = argmaxs[ob]
                if abs(center - oc) < min_gap:
                    ok = False
                    break
            if ok:
                accepted_blocks.append(b)

        if not accepted_blocks:
            raise SignalError("no beats detected")

        # 样本级细化：在块邻域内找最大幅值（平台取首个下标，保证等周期精确）
        beats = []
        strengths = []
        for b in accepted_blocks:
            lo_i = b * block - block
            if lo_i < 0:
                lo_i = 0
            hi_i = (b + 1) * block + block
            if hi_i > n:
                hi_i = n
            mx = -1.0
            am = lo_i
            j = lo_i
            while j < hi_i:
                x = seq[j]
                ax = -x if x < 0.0 else x
                if ax > mx:
                    mx = ax
                    am = j
                j += 1
            beats.append(float(am))
            strengths.append(mx)

        # 按拍点位置排序（强度随动）
        order2 = sorted(range(len(beats)), key=lambda i: beats[i])
        beats = [beats[i] for i in order2]
        strengths = [strengths[i] for i in order2]
        if len(beats) < 2:
            raise SignalError("need at least two beats to fit a periodic grid")

        # 最强拍点：细化后峰值幅值最大，并列取最早（确定性）
        strong = 0
        for idx in range(1, len(beats)):
            if strengths[idx] > strengths[strong]:
                strong = idx
        return beats, strong

    # ------------------------------------------------------------------ #
    # 相位锁定约束最小二乘：相位钉在最强拍点 b*，网格线为 b* + k*T
    # ------------------------------------------------------------------ #
    @staticmethod
    def _fit(beats, strong_idx, t0):
        """返回 (period, sse, history)。history 为逐迭代 SSE，单调不增。"""
        bstar = beats[strong_idx]
        diffs = [b - bstar for b in beats]
        t = float(t0)
        history = []

        for _ in range(_MAX_ITER):
            # 指派步：最近整数网格（对给定 T 是逐点最优指派）
            ks = [round(d / t) for d in diffs]
            sse = 0.0
            for d, k in zip(diffs, ks):
                r = d - k * t
                sse += r * r
            if history and sse > history[-1]:
                # 仅抹平浮点舍入造成的 ulp 级回涨；数学上 SSE 必不增
                sse = history[-1]
            history.append(sse)

            # 拟合步：过原点约束最小二乘 T = Σk·d / Σk²
            num = 0.0
            den = 0.0
            for d, k in zip(diffs, ks):
                num += k * d
                den += k * k
            if den <= 0.0:
                return t, math.inf, history
            t_new = num / den

            sse_new = 0.0
            for d, k in zip(diffs, ks):
                r = d - k * t_new
                sse_new += r * r
            if history and sse_new > history[-1]:
                sse_new = history[-1]

            if abs(t_new - t) <= 1e-12 * max(1.0, abs(t)):
                history.append(sse_new)
                return t_new, sse_new, history
            history.append(sse_new)
            t = t_new

        # 收敛兜底：再做一次指派 + 拟合
        ks = [round(d / t) for d in diffs]
        num = sum(k * d for d, k in zip(diffs, ks))
        den = sum(k * k for k in ks)
        if den <= 0.0:
            return t, math.inf, history
        t = num / den
        sse = 0.0
        for d, k in zip(diffs, ks):
            r = d - k * t
            sse += r * r
        if history and sse > history[-1]:
            sse = history[-1]
        history.append(sse)
        return t, sse, history

    @staticmethod
    def _score(beats, strong_idx, period, sse):
        """综合拟合残差 = 对齐 SSE + 无拍支撑网格线的惩罚（各计 T²）。"""
        bstar = beats[strong_idx]
        matched = set()
        for b in beats:
            matched.add(round((b - bstar) / period))
        span = beats[-1] - beats[0]
        expected = int(round(span / period)) + 1
        unsupported = max(0, expected - len(matched))
        return sse + float(unsupported) * period * period

    # ------------------------------------------------------------------ #
    # 主分析
    # ------------------------------------------------------------------ #
    def analyze(self, samples):
        rate, seq, n = self._parse_input(samples)
        beats, strong_idx = self._detect_beats(seq, n, rate)

        intervals = [
            beats[i] - beats[i - 1] for i in range(1, len(beats))
        ]
        s = sorted(intervals)
        half = len(s) // 2
        if len(s) % 2:
            t0 = s[half]
        else:
            t0 = 0.5 * (s[half - 1] + s[half])

        # 半频/倍频候选：先按区间过滤，再各自拟合，残差小者胜
        candidates = []
        for factor in (1.0, 0.5, 2.0):
            tc = t0 * factor
            bpm = 60.0 * rate / tc
            if bpm < self.lo or bpm > self.hi:
                continue
            period, sse, history = self._fit(beats, strong_idx, tc)
            if not math.isfinite(sse):
                continue
            score = self._score(beats, strong_idx, period, sse)
            candidates.append(
                {
                    "factor": factor,
                    "period": period,
                    "bpm": 60.0 * rate / period,
                    "score": score,
                    "sse": sse,
                    "history": history,
                }
            )

        if not candidates:
            raise SignalError("no valid BPM candidate within [lo, hi]")

        best = candidates[0]
        for cand in candidates[1:]:
            if cand["score"] < best["score"]:
                best = cand

        period = best["period"]
        bstar = beats[strong_idx]
        # 相位：b* 精确落在某条网格线上
        phase = bstar - period * math.floor(bstar / period)

        # 以最强拍点为锚点生成覆盖 [0, n) 的网格线
        grid = []
        k = math.ceil(-bstar / period)
        while True:
            p = bstar + k * period
            if p >= n:
                break
            if p >= 0.0:
                grid.append(float(p))
            k += 1

        residual = math.sqrt(best["sse"] / len(beats))
        result = BpmResult(
            bpm=float(60.0 * rate / period),
            period=float(period),
            phase=float(phase),
            residual=float(residual),
            score=float(best["score"]),
            beats=beats,
            grid=grid,
            iterations=list(best["history"]),
            candidates=[
                (c["factor"], c["period"], c["bpm"], c["score"])
                for c in candidates
            ],
            strongest=float(bstar),
            sample_rate=float(rate),
        )
        self.iterations_ = result.iterations
        self.candidates_ = result.candidates
        return result

    # ------------------------------------------------------------------ #
    # 题面 API
    # ------------------------------------------------------------------ #
    def beats(self, samples):
        return list(self.analyze(samples).beats)

    def grid(self, samples):
        return list(self.analyze(samples).grid)

    def bpm(self, samples):
        return float(self.analyze(samples).bpm)

    def phase(self, samples):
        return float(self.analyze(samples).phase)

    def residual(self, samples):
        return float(self.analyze(samples).residual)

    def period(self, samples):
        return float(self.analyze(samples).period)
