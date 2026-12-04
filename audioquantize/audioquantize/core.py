"""audioquantize 核心 API（仅标准库）。

量化分两步，两步都可独立调用：

1. :meth:`Quantize.snap` —— 网格吸附与最短时值钳制：

   * 起点吸附到最近的网格线 ``round(start / grid) * grid``；
   * 时长吸附到最近的网格整数倍后，再钳制为不小于最短时值：
     ``max(round(dur / grid) * grid, min_dur)``；
   * 事件数、事件顺序与轨道字段均保持不变，输入不被修改。

   吸附后的解析式为 ``(round(start/grid)*grid,
   max(round(dur/grid)*grid, min_dur))``，浮点误差 ≤1e-12，且
   ``dur >= min_dur`` 恒成立。

2. :meth:`Quantize.resolve` —— 同轨重叠消解：

   * 轨道内按 ``(start, 到达顺序)`` 排序（排序稳定，等起点者保留先到
     者优先）；
   * 后到事件若与已放置事件的终点重叠，则把它的起点压缩到前者的终点
     （终点尽量保持不变，即后到者被压缩）；
   * 若压缩后剩余空间不足最短时值，终点顺延到 ``起点 + min_dur`` 并按
     链式顺序继续放置，保证轨道内事件两两不重叠；
   * 结果按输入位置写回，输出顺序与输入顺序一致。

完整流水线为 ``resolve(snap(events))``，也可直接调用 :meth:`quantize`：
全吸附（起点/时长为网格整数倍、时长不短于最短时值）、事件数不变、
同轨事件两两不重叠。

事件输入支持两种形态：

* ``[(start, dur), ...]`` —— 单轨；
* ``[(track, start, dur), ...]`` —— 多轨，``track`` 为可哈希值（通常
  ``str``/``int``），不同轨道互不消解。

输出保持输入形态与顺序，数值字段均为 ``float``。

可区分错误（均继承 :class:`ValueError`，彼此之间没有继承关系）：

* :class:`GridError` —— 非法网格（非有限或 ``<= 0``）；
* :class:`MinDurationError` —— 非法最短时值（非有限或 ``<= 0``）；
* :class:`EventError` —— 非法事件（空序列、字段数不是 2/3、非有限数、
  负时长、轨道不可哈希、混用两种形态等）。
"""

from __future__ import annotations

import math

__all__ = [
    "Quantize",
    "QuantizeError",
    "GridError",
    "MinDurationError",
    "EventError",
    # 常见命名别名
    "InvalidGridError",
    "InvalidMinDurationError",
    "InvalidMinDurError",
    "InvalidEventsError",
    "InvalidEventError",
]

class QuantizeError(ValueError):
    """本模块所有 ``ValueError`` 的共同基类。"""


class GridError(QuantizeError):
    """非法网格间距（构造参数 ``grid``）。"""


class MinDurationError(QuantizeError):
    """非法最短时值（构造参数 ``min_dur``）。"""


class EventError(QuantizeError):
    """非法事件序列或事件字段。"""


# 便于调用方按常见命名捕获的可读别名（指向同一批错误类型）。
InvalidGridError = GridError
InvalidMinDurationError = MinDurationError
InvalidMinDurError = MinDurationError
InvalidEventsError = EventError
InvalidEventError = EventError


def _is_number(x):
    """有限实数（排除 bool，它虽然是 int 的子类但不应作为时间值）。"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    return math.isfinite(x)


def _positive(name, value, error_cls):
    if not _is_number(value) or value <= 0.0:
        raise error_cls(f"invalid {name}: {value!r}")
    return float(value)


class Quantize:
    def __init__(self, grid, min_dur):
        """构造量化器。

        Args:
            grid: 网格间距，有限正数。
            min_dur: 最短时值，有限正数。

        Raises:
            GridError: ``grid`` 非法。
            MinDurationError: ``min_dur`` 非法（与 ``GridError`` 可区分）。
        """
        self.grid = _positive("grid", grid, GridError)
        self.min_dur = _positive("min_dur", min_dur, MinDurationError)

    # ------------------------------------------------------------------ #
    # 输入校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _parse(events):
        """校验事件，返回 ``(fields, 规范化列表)``；``fields`` 为 2 或 3。"""
        if isinstance(events, (str, bytes)):
            raise EventError("events must be a sequence of tuples")
        try:
            items = list(events)
        except TypeError as exc:
            raise EventError("events must be iterable") from exc
        if not items:
            raise EventError("events must not be empty")

        fields = None
        out = []
        for item in items:
            if not isinstance(item, (tuple, list)):
                raise EventError(f"event must be a tuple or list: {item!r}")
            n = len(item)
            if n not in (2, 3):
                raise EventError(f"event must have 2 or 3 fields: {item!r}")
            if fields is None:
                fields = n
            elif fields != n:
                raise EventError("events mix 2-field and 3-field forms")

            if n == 2:
                track, start, dur = None, item[0], item[1]
            else:
                track, start, dur = item[0], item[1], item[2]
                try:
                    hash(track)
                except TypeError as exc:
                    raise EventError(f"track must be hashable: {track!r}") from exc

            if not _is_number(start) or not _is_number(dur):
                raise EventError(f"event has non-finite value: {item!r}")
            if dur < 0.0:
                raise EventError(f"event has negative duration: {item!r}")

            if n == 2:
                out.append((float(start), float(dur)))
            else:
                out.append((track, float(start), float(dur)))
        return fields, out

    @staticmethod
    def _emit(fields, events):
        if fields == 3:
            return [(t, s, d) for t, s, d in events]
        return [(s, d) for s, d in events]

    # ------------------------------------------------------------------ #
    # 吸附
    # ------------------------------------------------------------------ #
    def _snap_dur(self, dur):
        snapped = round(dur / self.grid) * self.grid
        if snapped < self.min_dur:
            snapped = self.min_dur
        return snapped

    def _snap_pair(self, start, dur):
        return (round(start / self.grid) * self.grid, self._snap_dur(dur))

    def snap(self, events):
        """把起点与时长吸附到网格，并把时长抬升到不短于最短时值。

        事件数、顺序、轨道字段不变；输入对象不被修改。
        """
        fields, items = self._parse(events)
        if fields == 2:
            out = [self._snap_pair(s, d) for s, d in items]
        else:
            out = [(t,) + self._snap_pair(s, d) for t, s, d in items]
        return self._emit(fields, out)

    # ------------------------------------------------------------------ #
    # 重叠消解
    # ------------------------------------------------------------------ #
    def _resolve_group(self, group):
        """对单轨的 ``(start, dur)`` 列表消解重叠，按原下标写回。"""
        n = len(group)
        result = [None] * n
        # 稳定排序：等起点时先到者在前。
        order = sorted(range(n), key=lambda i: group[i][0])
        prev_end = None
        for i in order:
            start, dur = group[i]
            orig_end = start + dur
            if prev_end is not None and start < prev_end:
                start = prev_end            # 后到者压缩：起点推到前者终点
            end = orig_end
            if end < start + self.min_dur:
                end = start + self.min_dur
            result[i] = (start, end - start)
            prev_end = end
        return result

    def resolve(self, events):
        """同轨重叠消解：后到者被压缩，事件两两不重叠、时长不短于最短值。

        输出顺序与输入一致，输入对象不被修改。
        """
        fields, items = self._parse(events)

        if fields == 2:
            resolved = self._resolve_group(items)
            return [(s, d) for s, d in resolved]

        member_index = {}
        for i, (t, s, d) in enumerate(items):
            member_index.setdefault(t, []).append(i)
        out = [None] * len(items)
        for members in member_index.values():
            group = [(items[i][1], items[i][2]) for i in members]
            resolved = self._resolve_group(group)
            for i, pair in zip(members, resolved):
                out[i] = (items[i][0],) + pair
        return [(t, s, d) for t, s, d in out]

    # ------------------------------------------------------------------ #
    # 组合
    # ------------------------------------------------------------------ #
    def quantize(self, events):
        """完整量化：``resolve(snap(events))``。"""
        return self.resolve(self.snap(events))
