"""audioswing —— 摇摆量化（细分网格 + 非线性摇摆曲线 + 力度联动）。

仅使用 Python 标准库。

时间单位与事件时间一致（以四分音符为 1 拍时：八分细分网格 ``grid=0.5``，
十六分细分网格 ``grid=0.25``）。

核心模型
--------
细分序号 ``i`` 的未摇摆网格时间为 ``i * grid``。

* 偶数序号是网格锚点（正拍 / 偶数细分），摇摆时**绝不移动**，
  ``position(2k) == 2k * grid``（浮点上直接返回乘积，误差为 0）。
* 奇数序号是相邻两个偶数锚点 ``(i-1)*grid`` 与 ``(i+1)*grid`` 之间的反拍
  细分。令归一化摇摆强度 ``amount = |2*ratio - 1| ∈ [0, 1]``
  （``ratio=0.5`` 时为 0，即直拍；``ratio=1`` 时为最大摇摆），方向由
  ``ratio-0.5`` 的符号决定。可配曲线 ``c`` 把强度塑形为
  ``shape = clamp(c(amount), 0, 1)``（默认恒等曲线），于是::

      position(i) = i*grid + sign(ratio-0.5) * shape * grid   (i 为奇数)

  默认线性曲线下该式等价于经典摇摆比例公式::

      position(i) = (i-1)*grid + ratio * (2*grid)              (i 为奇数)

  因此 ``Swing(0.5, 0.5).position(1) == 0.5``（直拍），
  ``Swing(0.5, 0.66).position(1) == 0.66``（约 2:1 摇摆）。

由于 ``shape ∈ [0, 1]``，任意合法参数下 ``position(i)`` 关于 ``i`` 单调
不减，且奇数点始终落在相邻偶数锚点构成的区间内 —— 这保证
:meth:`Swing.apply` 的输出保持顺序且不越出网格跨度。

力度联动
--------
:meth:`Swing.velocity` 把输入力度按**实际摇摆偏移量**
``link = |shape|``（随 ``ratio`` 与单调曲线单调变化）联动缩放::

    velocity(v) = float(v) * (1 + velocity_gain * link)

``ratio=0.5`` 时 ``link=0``，力度恒等；固定实例下该映射对输入力度严格
单调递增，跨摇摆比例时对非负力度单调。
"""

import math

__all__ = [
    "Swing",
    "SwingError",
    "InvalidGridError",
    "InvalidRatioError",
    "InvalidCurveError",
    "InvalidEventsError",
    "InvalidVelocityError",
    "InvalidIndexError",
    # 可区分报错的别名
    "GridError",
    "RatioError",
    "CurveError",
    "EventsError",
    "VelocityError",
    # 常用细分网格（拍）
    "GRID_EIGHTH",
    "GRID_SIXTEENTH",
    # 内置曲线名
    "CURVE_PRESETS",
]

#: 八分音符细分：每个细分占 0.5 拍（四分音符 = 1 拍）。
GRID_EIGHTH = 0.5
#: 十六分音符细分：每个细分占 0.25 拍。
GRID_SIXTEENTH = 0.25

#: 力度联动增益（满摇摆时力度最多放大 velocity_gain 倍）。
DEFAULT_VELOCITY_GAIN = 0.2

#: 曲线单调校验的采样点数。
_CURVE_SAMPLES = 129
_CURVE_EPS = 1e-12


class SwingError(ValueError):
    """audioswing 所有可预期错误的基类；本身是 :class:`ValueError` 子类。"""

    code = "swing_error"


class InvalidGridError(SwingError):
    """非法细分网格（``grid`` 不是有限正实数）。"""

    code = "invalid_grid"


class InvalidRatioError(SwingError):
    """非法摇摆比例（``ratio`` 不在 [0, 1] 内或不是有限实数）。"""

    code = "invalid_ratio"


class InvalidCurveError(SwingError):
    """非法摇摆曲线（名称未知、不可调用或非单调）。"""

    code = "invalid_curve"


class InvalidEventsError(SwingError):
    """非法事件列表（为空、结构错误、含非有限时间/力度）。"""

    code = "invalid_events"


class InvalidVelocityError(SwingError):
    """非法力度值（不是有限实数）。"""

    code = "invalid_velocity"


class InvalidIndexError(SwingError):
    """非法细分序号（不是整数或整数浮点）。"""

    code = "invalid_index"


# 简短别名，便于调用方按名字捕获。
GridError = InvalidGridError
RatioError = InvalidRatioError
CurveError = InvalidCurveError
EventsError = InvalidEventsError
VelocityError = InvalidVelocityError


def _linear(x):
    return x


def _quadratic_in(x):
    return x * x


def _quadratic_out(x):
    return 1.0 - (1.0 - x) * (1.0 - x)


def _cubic(x):
    return x * x * x


def _smoothstep(x):
    return x * x * (3.0 - 2.0 * x)


def _sine(x):
    return math.sin(x * math.pi * 0.5)


def _expo(x):
    # 单调指数塑形：x=0 -> 2^-10，x=1 -> 1。
    return 2.0 ** (10.0 * x - 10.0)


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-12.0 * (x - 0.5)))


#: 可配摇摆曲线的内置预设。所有预设都在 [0, 1] 上单调不减。
CURVE_PRESETS = {
    "linear": _linear,
    "identity": _linear,
    "none": _linear,
    "default": _linear,
    "quadratic": _quadratic_in,
    "power2": _quadratic_in,
    "ease_in": _quadratic_in,
    "cubic": _cubic,
    "power3": _cubic,
    "ease_in_cubic": _cubic,
    "ease_out": _quadratic_out,
    "ease_out_quad": _quadratic_out,
    "smooth": _smoothstep,
    "smoothstep": _smoothstep,
    "ease_in_out": _smoothstep,
    "sine": _sine,
    "sin": _sine,
    "expo": _expo,
    "exponential": _expo,
    "sigmoid": _sigmoid,
}


def _finite_real(x, what, exc):
    """把 ``x`` 校验为有限实数并返回 ``float``，否则抛 ``exc``。"""
    if isinstance(x, bool):
        return float(x)
    if not isinstance(x, (int, float)):
        raise exc("%s 必须是有限实数，得到 %r（%s 类型）" % (what, x, type(x).__name__))
    fx = float(x)
    if not math.isfinite(fx):
        raise exc("%s 必须是有限实数，得到 %r" % (what, x))
    return fx


def _resolve_curve(curve):
    """解析曲线配置，返回单调的 callable ``c: [0,1] -> float``。"""
    if curve is None:
        return _linear, "linear"
    if isinstance(curve, str):
        name = curve.strip().lower()
        fn = CURVE_PRESETS.get(name)
        if fn is None:
            raise InvalidCurveError(
                "未知摇摆曲线 %r：内置可选 %s，或直接传入单调 callable"
                % (curve, sorted(set(CURVE_PRESETS))))
        return fn, name
    if callable(curve):
        # 采样校验：输出必须有限且单调不减（容差内）。
        prev = None
        for j in range(_CURVE_SAMPLES):
            x = j / (_CURVE_SAMPLES - 1)
            try:
                y = curve(x)
            except Exception as exc:  # 曲线自身抛错也归类为非法曲线
                raise InvalidCurveError("摇摆曲线在 x=%r 处求值失败：%s" % (x, exc)) from exc
            if isinstance(y, bool) or not isinstance(y, (int, float)):
                raise InvalidCurveError("摇摆曲线必须返回实数，在 x=%r 处得到 %r" % (x, y))
            yf = float(y)
            if not math.isfinite(yf):
                raise InvalidCurveError("摇摆曲线必须返回有限值，在 x=%r 处得到 %r" % (x, y))
            if prev is not None and yf + _CURVE_EPS < prev:
                raise InvalidCurveError(
                    "摇摆曲线必须单调不减，但采样发现 %.12g -> %.12g（x=%r）" % (prev, yf, x))
            prev = yf
        return curve, getattr(curve, "__name__", "custom") or "custom"
    raise InvalidCurveError(
        "摇摆曲线必须是曲线名（str）或单调 callable，得到 %r（%s 类型）"
        % (curve, type(curve).__name__))


class Swing:
    """摇摆量化器。

    参数
    ----
    grid:
        细分网格步长（拍）。``0.5`` 表示八分细分，``0.25`` 表示十六分
        细分；任何正的有限实数都可以。非法值抛 :class:`InvalidGridError`。
    ratio:
        摇摆比例，取值 [0, 1]。``0.5`` 为直拍；``0.66`` 约为经典
        三连音式 2:1 摇摆；越界或非有限值抛 :class:`InvalidRatioError`。
    curve:
        可选摇摆曲线：内置名称（``"linear"`` / ``"cubic"`` /
        ``"quadratic"`` / ``"ease_out"`` / ``"smooth"`` / ``"sine"`` /
        ``"expo"`` / ``"sigmoid"`` 等）或 ``c(amount) -> shape`` 的
        单调不减 callable，``amount∈[0,1]``。非法曲线抛
        :class:`InvalidCurveError`。
    velocity_gain:
        力度联动系数（非负有限实数，默认 0.2）。
    """

    def __init__(self, grid, ratio, curve=None, velocity_gain=DEFAULT_VELOCITY_GAIN):
        self.grid = _finite_real(grid, "细分网格 grid", InvalidGridError)
        if self.grid <= 0.0:
            raise InvalidGridError("细分网格 grid 必须是正数，得到 %r" % grid)

        self.ratio = _finite_real(ratio, "摇摆比例 ratio", InvalidRatioError)
        if not (0.0 <= self.ratio <= 1.0):
            raise InvalidRatioError(
                "摇摆比例 ratio 必须在 [0, 1] 内（0.5 为直拍），得到 %r" % ratio)

        self._curve, self.curve_name = _resolve_curve(curve)

        self.velocity_gain = _finite_real(velocity_gain, "力度联动系数 velocity_gain",
                                          InvalidVelocityError)
        if self.velocity_gain < 0.0:
            raise InvalidVelocityError("力度联动系数 velocity_gain 必须非负，得到 %r"
                                        % velocity_gain)

        # 归一化摇摆强度与方向；_shift 是奇数点相对自身网格位置的偏移
        # （单位：grid 步数），恒在 [-1, 1]，从而保证顺序与边界。
        signed = 2.0 * self.ratio - 1.0          # [-1, 1]
        self.swing_amount = abs(signed)           # [0, 1] 摇摆量
        if signed > 0.0:
            direction = 1.0
        elif signed < 0.0:
            direction = -1.0
        else:
            direction = 0.0
        shape = float(self._curve(self.swing_amount))
        if not math.isfinite(shape):
            raise InvalidCurveError("摇摆曲线在摇摆量 %r 处返回非有限值 %r"
                                    % (self.swing_amount, shape))
        if shape < 0.0:
            shape = 0.0
        elif shape > 1.0:
            shape = 1.0
        self._shift = direction * shape            # [-1, 1]

        # 力度联动系数（与实际时间偏移同源，随 ratio / 曲线单调）。
        self._velocity_factor = 1.0 + self.velocity_gain * abs(self._shift)

    # ------------------------------------------------------------------
    # 位置映射
    # ------------------------------------------------------------------
    @staticmethod
    def _check_index(i):
        if isinstance(i, bool):
            return int(i)
        if isinstance(i, int):
            return i
        if isinstance(i, float) and math.isfinite(i) and i.is_integer():
            return int(i)
        raise InvalidIndexError("细分序号 i 必须是整数，得到 %r（%s 类型）"
                                % (i, type(i).__name__))

    def position(self, i):
        """返回细分序号 ``i`` 对应的摇摆后时间（拍，``float``）。

        偶数序号严格等于 ``i * grid``；奇数序号按摇摆曲线与比例偏移。
        """
        idx = self._check_index(i)
        base = idx * self.grid
        if idx % 2 == 0:
            # 偶数细分锚点：不动。直接返回乘积以保证与未摇摆网格逐位一致。
            return float(base)
        return float(base + self._shift * self.grid)

    def positions(self, indices):
        """批量返回多个序号的摇摆位置（列表）。"""
        return [self.position(i) for i in indices]

    # ------------------------------------------------------------------
    # 力度联动
    # ------------------------------------------------------------------
    def velocity(self, v):
        """把输入力度 ``v`` 映射为与当前摇摆量联动的力度（``float``）。

        映射对 ``v`` 严格单调递增（正倍率）；对摇摆量
        ``|2*ratio-1|``（经单调曲线塑形）单调不减；``ratio=0.5`` 时
        恒等返回 ``float(v)``。
        """
        fv = _finite_real(v, "力度 velocity", InvalidVelocityError)
        return fv * self._velocity_factor

    # ------------------------------------------------------------------
    # 事件量化
    # ------------------------------------------------------------------
    @staticmethod
    def _nearest_index(t, grid, floor):
        # 最近细分序号；恰在半点时向 +∞ 方向取整（确定性 tie-break）。
        return int(floor(t / grid + 0.5))

    def apply(self, events):
        """把事件列表 ``[(time, velocity), ...]`` 摇摆量化。

        每个事件的时间先吸附到最近细分序号，再经 :meth:`position` 映射
        到摇摆网格；力度经 :meth:`velocity` 联动映射。返回新的
        ``[(new_time, new_velocity), ...]`` 列表，不修改输入。

        保证：事件数不变；输出时间为有限 float 且按输入顺序单调不减
        （输入按时间有序时）；每个输出时间落在其序号相邻偶数锚点区间内，
        因而不越出网格跨度。空列表或含 NaN/Inf/结构错误的事件抛
        :class:`InvalidEventsError`。
        """
        try:
            materialized = list(events)
        except TypeError as exc:
            raise InvalidEventsError("events 必须是事件序列 [(time, velocity), ...]，"
                                     "得到不可迭代对象 %r" % (events,)) from exc
        if not materialized:
            raise InvalidEventsError("事件列表不能为空：至少需要一个 (time, velocity) 事件")

        grid = self.grid
        shift = self._shift
        vel_factor = self._velocity_factor
        floor = math.floor
        out = []
        append = out.append

        for ev in materialized:
            # 结构校验：必须是恰好两个元素的 tuple/list（拒绝字符串）。
            if isinstance(ev, (str, bytes)) or not isinstance(ev, (tuple, list)):
                raise InvalidEventsError(
                    "每个事件必须是 (time, velocity) 二元组，得到 %r（%s 类型）"
                    % (ev, type(ev).__name__))
            if len(ev) != 2:
                raise InvalidEventsError("每个事件必须恰好包含 (time, velocity) 两个字段，"
                                         "得到 %r" % (ev,))
            t = ev[0]
            v = ev[1]
            if isinstance(t, bool) or not isinstance(t, (int, float)):
                raise InvalidEventsError("事件时间必须是有限实数，得到 %r（%s 类型）"
                                         % (t, type(t).__name__))
            tf = float(t)
            if not math.isfinite(tf):
                raise InvalidEventsError("事件时间必须是有限实数，得到 %r" % (t,))
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise InvalidEventsError("事件力度必须是有限实数，得到 %r（%s 类型）"
                                         % (v, type(v).__name__))
            vf = float(v)
            if not math.isfinite(vf):
                raise InvalidEventsError("事件力度必须是有限实数，得到 %r" % (v,))

            idx = self._nearest_index(tf, grid, floor)
            base = idx * grid
            if idx % 2 == 0:
                new_t = float(base)
            else:
                new_t = float(base + shift * grid)
            new_v = vf * vel_factor
            append((new_t, new_v))

        return out

    # 语义别名：量化 / 处理。
    quantize = apply
    process = apply

    def __repr__(self):
        return ("Swing(grid=%r, ratio=%r, curve=%r, velocity_gain=%r)"
                % (self.grid, self.ratio, self.curve_name, self.velocity_gain))
