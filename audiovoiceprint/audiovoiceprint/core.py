"""audiovoiceprint: 频谱哈希声纹指纹（峰值对 + 倒排索引）。

仅使用 Python 标准库。流程：

1. STFT：对波形均匀取若干帧、加 Hann 窗，用自写 radix-2 FFT 求功率谱；
2. 每帧取功率谱局部极大值作为频谱峰值（相对门限过滤噪声）；
3. 峰值按 ``bands`` 个频带量化为整数档位 ``f``；同帧配对 ``dt=0``，
   跨帧配对按帧差量化到 ``1..dt_bins-1`` 的 ``dt`` 档，生成
   ``(f1, f2, dt)`` 整数三元组哈希；
4. 倒排索引保存 ``hash -> labels``，同时按 label 保存去重哈希集合，
   因此同一指纹重复插入天然去重；
5. 查询与倒排表求交，按命中数降序、同命中数按 label 首次入索引的
   时间顺序稳定排序。

全部统计量都是确定性整数：同一输入与参数必得相同哈希列表；查询命中数
恰等于暴力求交所得到的集合大小。
"""

import math

__all__ = [
    "VoicePrint",
    "InvalidQuantizationError",
    "InvalidQueryError",
]

# 分析帧长（2 的幂）与取帧数上限。
_N_FFT = 32
_MAX_FRAMES = 4
_MIN_FFT = 8
_MAX_FFT = 1024
# 每帧峰值数、跨帧参与配对的锚点/目标数、最大帧差数。
_MIN_PEAKS = 2
_MAX_PEAKS = 3
_FANOUT = 2
_GAP_CAP = 3
# 峰值相对门限（相对本帧最强峰）。
_PEAK_REL_THRESHOLD = 0.10

_PLAN_CACHE = {}
_WINDOW_CACHE = {}
_BANDMAP_CACHE = {}


class InvalidQuantizationError(ValueError):
    """非法量化参数（bands / dt_bins）。"""


class InvalidQueryError(ValueError):
    """非法查询/建索引输入（波形或 label）。"""


def _fft_plan(n):
    """预计算 (bit-reversal 索引, 蝶形操作表)。

    操作表展开为 ``(i, j, wr, wi)`` 四元组并预先展平；第一级长度 2 的蝶形
    旋转因子恒为 1，单独以 ``(i, j)`` 存储并省掉乘法，运行期只做整数索引
    和浮点乘加，避免逐蝶形创建复数对象。
    """
    plan = _PLAN_CACHE.get(n)
    if plan is not None:
        return plan
    bits = n.bit_length() - 1
    rev = [0] * n
    for i in range(1, n):
        rev[i] = (rev[i >> 1] >> 1) | ((i & 1) << (bits - 1))
    levels = []
    length = 2
    while length <= n:
        half = length >> 1
        if length == 2:
            levels.append([(start, start + 1) for start in range(0, n, 2)])
        else:
            ang = -2.0 * math.pi / length
            cos_w = [math.cos(ang * k) for k in range(half)]
            sin_w = [math.sin(ang * k) for k in range(half)]
            levels.append([
                (start + k, start + k + half, cos_w[k], sin_w[k])
                for start in range(0, n, length)
                for k in range(half)
            ])
        length <<= 1
    plan = (rev, levels)
    _PLAN_CACHE[n] = plan
    return plan


def _power_spectrum(frame, window):
    """实数帧 -> ``0..n/2``（含）的功率谱（幅度平方）。"""
    n = len(frame)
    rev, levels = _fft_plan(n)
    # 先在原始时间轴上加窗，再做 bit-reversal 重排。
    re = [frame[rev[i]] * window[rev[i]] for i in range(n)]
    im = [0.0] * n
    for i, j in levels[0]:
        ur = re[i]
        vr = re[j]
        re[i] = ur + vr
        re[j] = ur - vr
    for ops in levels[1:]:
        for i, j, wr, wi in ops:
            ur = re[i]
            ui = im[i]
            vr = re[j]
            vi = im[j]
            tr = vr * wr - vi * wi
            ti = vr * wi + vi * wr
            re[i] = ur + tr
            im[i] = ui + ti
            re[j] = ur - tr
            im[j] = ui - ti
    return [re[k] * re[k] + im[k] * im[k] for k in range(n // 2 + 1)]


def _real_power_spectrum(frame, window, plan):
    """实数帧的打包 FFT：只用 n/2 点的复 FFT 求 n 点功率谱。

    把偶/奇采样分别装入实部/虚部做 n/2 点 FFT，再用共轭对称拆分恢复
    各频点，计算量约减半。``plan`` 见 :func:`_real_plan`。
    """
    rev, levels, twiddle, half = plan
    n = half * 2
    re = [frame[2 * rev[i]] * window[2 * rev[i]] for i in range(half)]
    im = [frame[2 * rev[i] + 1] * window[2 * rev[i] + 1] for i in range(half)]
    for i, j in levels[0]:
        ur = re[i]
        vr = re[j]
        ui = im[i]
        vi = im[j]
        re[i] = ur + vr
        re[j] = ur - vr
        im[i] = ui + vi
        im[j] = ui - vi
    for ops in levels[1:]:
        for i, j, wr, wi in ops:
            ur = re[i]
            ui = im[i]
            vr = re[j]
            vi = im[j]
            tr = vr * wr - vi * wi
            ti = vr * wi + vi * wr
            re[i] = ur + tr
            im[i] = ui + ti
            re[j] = ur - tr
            im[j] = ui - ti
    out = [0.0] * (half + 1)
    for k in range(half + 1):
        ar = re[k % half]
        ai = im[k % half]
        br = re[(half - k) % half]
        bi = im[(half - k) % half]
        # Z[N-k] 的共轭对称分量。
        er = (ar + br) * 0.5
        ei = (ai - bi) * 0.5
        dr = (ai + bi) * 0.5
        di = (br - ar) * 0.5
        wr, wi = twiddle[k]
        xr = er + wr * dr - wi * di
        xi = ei + wr * di + wi * dr
        out[k] = xr * xr + xi * xi
    return out


_REAL_PLAN_CACHE = {}


def _real_plan(n):
    """n 点实序列 FFT 所需的 ``n/2`` 点复 FFT 计划与拆分旋转因子。"""
    plan = _REAL_PLAN_CACHE.get(n)
    if plan is None:
        half = n // 2
        rev, levels = _fft_plan(half)
        twiddle = [
            (math.cos(-2.0 * math.pi * k / n), math.sin(-2.0 * math.pi * k / n))
            for k in range(half + 1)
        ]
        plan = (rev, levels, twiddle, half)
        _REAL_PLAN_CACHE[n] = plan
    return plan


def _window(n):
    w = _WINDOW_CACHE.get(n)
    if w is None:
        w = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (n - 1)) for i in range(n)]
        _WINDOW_CACHE[n] = w
    return w


def _band_map(n_fft, bands):
    """频点 -> 频带档位的确定性量化表，值域 ``[0, bands)``。"""
    key = (n_fft, bands)
    bm = _BANDMAP_CACHE.get(key)
    if bm is None:
        half = n_fft // 2
        denom = half + 1
        bm = [min(bands - 1, (k * bands) // denom) for k in range(half + 1)]
        _BANDMAP_CACHE[key] = bm
    return bm


def _as_signal(samples):
    """输入 -> 实数序列；非法输入抛 :class:`InvalidQueryError`。

    用一次 ``sum`` 完成 NaN/Inf 检测（NaN 与 Inf 都会污染求和结果），
    避免逐元素 ``isfinite`` 的开销与整体复制。
    """
    if samples is None:
        raise InvalidQueryError("query samples must not be None")
    if isinstance(samples, (str, bytes, bytearray, memoryview)):
        raise InvalidQueryError("query samples must be a sequence of numbers")
    try:
        raw = samples if isinstance(samples, (list, tuple)) else tuple(samples)
    except TypeError:
        raise InvalidQueryError("query samples must be an iterable of numbers")
    if not raw:
        raise InvalidQueryError("query samples must be non-empty")
    try:
        total = sum(raw)
        finite = math.isfinite(total)
    except (TypeError, ValueError, OverflowError):
        raise InvalidQueryError("query samples must be finite real numbers")
    if not finite:
        raise InvalidQueryError("query samples must be finite real numbers")
    return raw


def _frame_positions(n, n_fft, max_frames):
    """帧起点序列：短于帧长时补零成单帧；否则逐跳取帧覆盖整段信号。

    覆盖式取帧能保证信号的任意局部都有机会成为峰值，避免均匀稀疏采样
    恰好跳过短暂事件。帧数受 ``max_frames`` 限制，长信号则由调用方
    降低采样密度。
    """
    if n <= n_fft:
        return (0,)
    count = 1 + (n - n_fft) // max(1, n_fft // 2)
    if count <= max_frames:
        return tuple(start * (n_fft // 2) for start in range(count))
    span = n - n_fft
    return tuple((span * k) // (max_frames - 1) for k in range(max_frames))


def _frame_peaks(mag, band_map, peak_limit):
    """一帧功率谱的局部极大值 -> 频带档位列表（按强度降序）。

    先取不低于左右邻点的局部极大值，再按本帧最强峰的比例做相对门限；
    若过滤后不足两个峰，则退回到最强局部极大值继续保留次强峰，保证
    峰值对一定能生成哈希。全零（静音）帧返回空列表。
    """
    half = len(mag) - 1
    if half < 2:
        return []
    found = []
    strongest = 0.0
    # 排除直流与 Nyquist 频点，避免伪峰。
    for k in range(1, half):
        m = mag[k]
        if m < mag[k - 1] or m <= mag[k + 1]:
            continue
        if m > strongest:
            strongest = m
        found.append((m, k))
    if not found or strongest <= 0.0:
        return []
    threshold = strongest * _PEAK_REL_THRESHOLD
    found = [item for item in found if item[0] >= threshold]
    if len(found) < _MIN_PEAKS:
        # 极端窄带输入只有一个显著局部极大值：按强度取 top-N 补齐。
        found = [(mag[k], k) for k in range(1, half)
                 if mag[k] >= mag[k - 1] and mag[k] > mag[k + 1]]
    found.sort(key=lambda item: (-item[0], item[1]))
    if len(found) > peak_limit:
        found = found[:peak_limit]
    return [band_map[k] for _, k in found]


def _dt_level(gap, gap_cap, dt_bins):
    """帧差 ``gap`` -> ``[0, dt_bins)`` 的整数 dt 档位。"""
    if dt_bins <= 1 or gap_cap <= 0:
        return 0
    level = 1 + ((gap - 1) * (dt_bins - 1)) // gap_cap
    if level > dt_bins - 1:
        level = dt_bins - 1
    return level


def _extract(signal, bands, dt_bins):
    """波形 -> 去重且按字典序排序的 ``(f1, f2, dt)`` 整数哈希列表。"""
    n = len(signal)
    n_fft = _N_FFT if n >= _N_FFT else max(_MIN_FFT, 1 << (n - 1).bit_length())
    if n_fft > _MAX_FFT:
        n_fft = _MAX_FFT
    window = _window(n_fft)
    band_map = _band_map(n_fft, bands)
    peak_limit = max(_MIN_PEAKS, min(_MAX_PEAKS, bands))

    positions = _frame_positions(n, n_fft, _MAX_FRAMES)
    real_plan = _real_plan(n_fft)
    frame_peaks = []
    for start in positions:
        if n <= n_fft:
            frame = [signal[i] if i < n else 0.0 for i in range(n_fft)]
        else:
            frame = signal[start:start + n_fft]
        spectrum = _real_power_spectrum(frame, window, real_plan)
        frame_peaks.append(_frame_peaks(spectrum, band_map, peak_limit))

    hashes = set()
    bins = bands
    stride = dt_bins

    # 同帧配对，dt 量化为 0：先编码成整数加速集合操作，再解码回三元组。
    for peaks in frame_peaks:
        size = len(peaks)
        for a in range(size):
            base = peaks[a] * bins
            for b in range(a + 1, size):
                hashes.add((base + peaks[b]) * stride)

    # 跨帧配对：锚点与后续 1..gap_cap 帧内最强的若干峰值配对。
    gap_cap = min(_GAP_CAP, max(0, len(frame_peaks) - 1), dt_bins)
    for i, peaks in enumerate(frame_peaks):
        anchors = peaks[:_FANOUT]
        for gap in range(1, gap_cap + 1):
            j = i + gap
            if j >= len(frame_peaks):
                break
            targets = frame_peaks[j][:_FANOUT]
            if not targets:
                continue
            dt = _dt_level(gap, gap_cap, dt_bins)
            for f1 in anchors:
                base = f1 * bins
                for f2 in targets:
                    hashes.add((base + f2) * stride + dt)

    # 单射编码 (f1*f2组合,dt) -> 整数；解码恢复 (f1, f2, dt)。
    return sorted(
        (code // (bins * stride), (code // stride) % bins, code % stride)
        for code in hashes
    )


class VoicePrint:
    """频谱哈希声纹索引。

    ``bands`` 为频率量化档数、``dt_bins`` 为时间差量化档数，均须为 >0 的
    整数，否则抛 :class:`InvalidQuantizationError`；波形或 label 非法抛
    :class:`InvalidQueryError`。
    """

    def __init__(self, bands, dt_bins):
        if isinstance(bands, bool) or not isinstance(bands, int) or bands <= 0:
            raise InvalidQuantizationError("bands must be a positive integer")
        if isinstance(dt_bins, bool) or not isinstance(dt_bins, int) or dt_bins <= 0:
            raise InvalidQuantizationError("dt_bins must be a positive integer")
        self.bands = bands
        self.dt_bins = dt_bins
        self._postings = {}       # hash -> set(label)
        self._label_hashes = {}   # label -> set(hash)，天然去重
        self._label_order = {}    # label -> 首次插入序号
        self._next_order = 0

    def _hash_values(self, samples):
        signal = _as_signal(samples)
        try:
            return _extract(signal, self.bands, self.dt_bins)
        except TypeError:
            # Decimal / Fraction 等实数类型：转成 float 后重试；无法转换则报错。
            try:
                coerced = tuple(float(x) for x in signal)
                finite = math.isfinite(sum(coerced))
            except (TypeError, ValueError, OverflowError):
                raise InvalidQueryError("query samples must be finite real numbers")
            if not finite:
                raise InvalidQueryError("query samples must be finite real numbers")
            return _extract(coerced, self.bands, self.dt_bins)

    def hashes(self, samples):
        """返回输入波形的去重哈希列表；元素是 ``(f1, f2, dt)`` 整数元组。"""
        return list(self._hash_values(samples))

    def index(self, samples, label):
        """建索引；同一 label 下重复哈希自动去重。返回本次哈希列表。"""
        values = self._hash_values(samples)
        try:
            hash(label)
        except TypeError:
            raise InvalidQueryError("label must be hashable")
        label_hashes = self._label_hashes.get(label)
        if label_hashes is None:
            label_hashes = set()
            self._label_hashes[label] = label_hashes
            self._label_order[label] = self._next_order
            self._next_order += 1
        postings = self._postings
        for h in values:
            if h in label_hashes:
                continue
            label_hashes.add(h)
            bucket = postings.get(h)
            if bucket is None:
                bucket = set()
                postings[h] = bucket
            bucket.add(label)
        return list(values)

    def query(self, samples):
        """查询：返回 ``[(label, 命中数), ...]``。

        命中数降序；同命中数按 label 首次入索引的时间先后稳定排序。
        """
        values = self._hash_values(samples)
        counts = {}
        postings = self._postings
        for h in values:
            bucket = postings.get(h)
            if bucket is None:
                continue
            for label in bucket:
                counts[label] = counts.get(label, 0) + 1
        order = self._label_order
        ordered = sorted(
            counts.items(),
            key=lambda item: (-item[1], order.get(item[0], 0)),
        )
        return [(label, hits) for label, hits in ordered]

    def __len__(self):
        return len(self._label_hashes)
