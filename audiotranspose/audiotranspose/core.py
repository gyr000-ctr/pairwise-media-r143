"""audiotranspose —— 移调：音级映射 + 音域钳制 + 调性保持（仅标准库）。

模型
----
MIDI 音高是整数半音坐标。移调是**整数半音加法**，因此

* ``shifted = midi + semis`` 精确可算，解析式误差恒为 0（≤1e-12）；
* ``shifted % 12`` 与 ``midi % 12`` 的差恰为 ``semis % 12``，
  即同调性（同一音级集合）下各音符之间的音级差（pitch-class 间隔）
  除整八度外完全保留，每次移调只平移音级，不改变音级差；
* ``semis == 0`` 时 ``apply`` 返回与输入逐元素相等的列表（恒等）。

音域钳制 / 八度回折
------------------
构造时给定音域 ``[lo, hi]``（闭区间，整数 MIDI）。每次 :meth:`Transpose.fold`
把音高按**整八度（12 个半音）**平移回音域，因而音级 ``midi % 12`` 不变：

* 用了几个八度回折由返回值 :meth:`Transpose.last_octaves` 给出（``0``
  表示未回折）；
* 最近一次 :meth:`Transpose.apply` 中被回折的音符下标列表由
  :meth:`Transpose.folded` 返回，可直接断言（可测的标记）。

若音域宽度不足一个八度（``hi - lo < 11``），任何整八度平移都可能无法把
音高留在区间内。此时在回折到最近的合法八度副本后，再做最后一次确定性
钳制：高于 ``hi`` 则落到 ``hi``，低于 ``lo`` 则落到 ``lo``。钳制会牺牲
音级，因此这种情况下音级保持按“可回折则保持、不可回折则钳制”的规则
处理（钳制一直会被标记为回折，可在 :meth:`folded` / :meth:`last_octaves`
上观测到）。

可区分报错
----------
所有错误继承 :class:`TransposeError`（其为 :class:`ValueError` 子类），
且彼此之间没有继承关系：

* :class:`RangeError` —— 非法音域（``lo``/``hi`` 非整数、布尔值、
  非有限、或 ``lo > hi``）；
* :class:`SemitoneError` —— 非法移调量（``semis`` 非整数或布尔值）；
* :class:`NoteError` —— 非法音符序列（为空、不可迭代、音符非整数、
  音符不在构造音域内）。
"""

from __future__ import annotations

__all__ = [
    "Transpose",
    "TransposeError",
    "RangeError",
    "SemitoneError",
    "NoteError",
    # 常见命名别名（指向同一批错误类型）
    "InvalidRangeError",
    "InvalidSemitonesError",
    "InvalidSemitoneError",
    "InvalidTransposeError",
    "InvalidNotesError",
    "InvalidNoteError",
]

#: 一个八度包含的半音数。
OCTAVE = 12

#: 便于外部断言用的常量：移调 0 半音即恒等。
IDENTITY_SEMITONES = 0


class TransposeError(ValueError):
    """本模块所有可预期错误的共同基类（本身是 :class:`ValueError` 子类）。"""

    code = "transpose_error"


class RangeError(TransposeError):
    """非法音域（构造参数 ``lo`` / ``hi``）。"""

    code = "invalid_range"


class SemitoneError(TransposeError):
    """非法移调量（``semis`` 不是整数半音数）。"""

    code = "invalid_semitones"


class NoteError(TransposeError):
    """非法音符序列（为空、不可迭代、音符非整数或越界）。"""

    code = "invalid_notes"


# 便于调用方按常见命名捕获的可读别名（指向同一批错误类型）。
InvalidRangeError = RangeError
InvalidSemitonesError = SemitoneError
InvalidSemitoneError = SemitoneError
InvalidTransposeError = SemitoneError
InvalidNotesError = NoteError
InvalidNoteError = NoteError


def _is_int(value):
    """严格整数（排除 ``bool``，它虽然是 ``int`` 子类但不是音高）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _check_range_bound(value, name):
    if not _is_int(value):
        raise RangeError("音域 %s 必须是整数 MIDI 音高，收到 %r" % (name, value))
    return int(value)


def _check_semitones(semis):
    if not _is_int(semis):
        raise SemitoneError(
            "移调量 semis 必须是整数半音数，收到 %r" % (semis,)
        )
    return int(semis)


class Transpose:
    """按半音数移调 + 音域钳制（整八度回折，音级保持）。

    Parameters
    ----------
    lo, hi : int
        音域下界 / 上界（整数 MIDI 音高，闭区间，要求 ``lo <= hi``）。

    Raises
    ------
    RangeError
        ``lo`` / ``hi`` 不是整数，或 ``lo > hi``。
    """

    def __init__(self, lo, hi):
        lo = _check_range_bound(lo, "lo")
        hi = _check_range_bound(hi, "hi")
        if lo > hi:
            raise RangeError("音域下界 lo 不能大于上界 hi（收到 [%d, %d]）" % (lo, hi))
        self.lo = lo
        self.hi = hi
        self._folded = []
        self._last_octaves = 0

    # ------------------------------------------------------------------ #
    # 音域信息
    # ------------------------------------------------------------------ #
    @property
    def width(self):
        """音域宽度（半音数，闭区间长度 ``hi - lo``）。"""
        return self.hi - self.lo

    @property
    def spans_octave(self):
        """音域是否宽到至少能容纳一个完整八度（``hi - lo >= 11``）。"""
        return self.width >= OCTAVE - 1

    # ------------------------------------------------------------------ #
    # 八度回折
    # ------------------------------------------------------------------ #
    def fold(self, midi):
        """把单个 MIDI 音高按整八度回折进音域 ``[lo, hi]``。

        只做 12 半音的整数平移，因此只要回折能落回区间，音级
        ``midi % 12`` 就保持不变。音域窄于一个八度、无法仅靠八度平移
        落入时，再确定性钳制到最近的合法边界。

        Parameters
        ----------
        midi : int
            任意整数 MIDI 音高。

        Returns
        -------
        int
            回折后的音高，保证落在 ``[lo, hi]``。

        Raises
        ------
        NoteError
            ``midi`` 不是整数。
        """
        if not _is_int(midi):
            raise NoteError("midi 音高必须是整数，收到 %r" % (midi,))
        out, octaves = self._fold_with_count(int(midi))
        self._last_octaves = octaves
        return out

    def _fold_with_count(self, midi):
        """返回 ``(folded, octaves)``；``octaves`` 为回折所用的八度数。

        用纯整数运算，避免任何浮点误差；结果确定性。
        """
        lo = self.lo
        hi = self.hi
        if lo <= midi <= hi:
            return midi, 0
        if midi > hi:
            # 找到最大的 k 使 midi - 12*k <= hi，即 k = ceil((midi-hi)/12)。
            k = -((hi - midi) // OCTAVE)  # Python 向下取整：等价于 ceil
            out = midi - OCTAVE * k
            if out < lo:  # 窄音域兜底：钳制到上界
                return hi, abs(k)
            return out, abs(k)
        # midi < lo
        k = -((midi - lo) // OCTAVE)  # 使 midi + 12*k >= lo 的最小 k
        out = midi + OCTAVE * k
        if out > hi:  # 窄音域兜底：钳制到下界
            return lo, abs(k)
        return out, abs(k)

    def last_octaves(self):
        """最近一次 :meth:`fold` 或 :meth:`apply` 回折所用的最大八度数。

        返回 ``0`` 表示未发生回折；``apply`` 返回所有音符中的最大值。
        可用于断言“超出音域确实按八度回折”。
        """
        return self._last_octaves

    def folded(self):
        """最近一次 :meth:`apply` 中被回折（音高发生改变）的音符下标列表。

        返回新列表；下标按输入顺序，直接对应 ``apply`` 输出中发生回折的
        位置。未调用过 ``apply`` 时返回空列表。
        """
        return list(self._folded)

    # ------------------------------------------------------------------ #
    # 移调
    # ------------------------------------------------------------------ #
    def apply(self, notes, semis):
        """对音符序列整体移调 ``semis`` 个半音并做音域钳制。

        Parameters
        ----------
        notes : 可迭代的 int
            MIDI 音符序列；每个音符必须是整数且落在构造音域
            ``[lo, hi]`` 内，序列不能为空。
        semis : int
            移调半音数（可正可负；``0`` 表示恒等）。

        Returns
        -------
        list[int]
            移调后的新列表（不修改输入）。被回折的音符下标随后可通过
            :meth:`folded` 获取。

        Raises
        ------
        SemitoneError
            ``semis`` 不是整数。
        NoteError
            序列为空、不可迭代、含非整数音符、音符超出构造音域。
        """
        semis = _check_semitones(semis)

        if isinstance(notes, (str, bytes, bytearray)):
            raise NoteError("音符序列必须是非空的可迭代整数序列，收到 %r" % (notes,))
        try:
            iterator = iter(notes)
        except TypeError:
            raise NoteError("音符序列不可迭代，收到 %r" % (notes,)) from None
        # 先物化为 list，保证空序列检测、确定性以及生成器支持。
        try:
            items = list(iterator)
        except TypeError:
            raise NoteError("音符序列不可迭代，收到 %r" % (notes,)) from None
        if not items:
            raise NoteError("音符序列不能为空")

        lo = self.lo
        hi = self.hi
        result = []
        folded_marks = []
        max_octaves = 0
        append = result.append
        for index, note in enumerate(items):
            if not _is_int(note):
                raise NoteError(
                    "音符必须是整数 MIDI 音高，第 %d 个收到 %r" % (index, note)
                )
            if note < lo or note > hi:
                raise NoteError(
                    "音符 %d 超出音域 [%d, %d]" % (note, lo, hi)
                )
            shifted = note + semis
            out, octaves = self._fold_with_count(shifted)
            if out != shifted:
                folded_marks.append(index)
            if octaves > max_octaves:
                max_octaves = octaves
            append(out)

        self._folded = folded_marks
        self._last_octaves = max_octaves
        return result

    # 便捷别名：与 apply 语义一致。
    def transpose(self, notes, semis):
        """等价于 :meth:`apply`。"""
        return self.apply(notes, semis)
