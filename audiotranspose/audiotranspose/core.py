"""audiotranspose 核心 API（仅标准库）。

按半音数对 MIDI 音符做移调，并对超出音域的结果按八度回折（音级保持）。

设计要点：
- 移调是半音整数的精确运算，结果为 int，解析式误差恒为 0（≤1e-12）。
- 回折只按 12 半音（一个八度）平移，保持音级（pitch class）不变；
  标记列表给出最近一次 apply 中被回折的音符下标，可直接断言。
- 非法音域抛 RangeError，非法移调量抛 TransposeError，二者均为
  ValueError 子类，可区分也可统一捕获。
"""

_OCTAVE = 12


class RangeError(ValueError):
    """非法音域（下界不是整数，或下界大于上界）。"""


class TransposeError(ValueError):
    """非法移调量（非整数半音数）。"""


class Transpose:
    """按半音移调 + 音域钳制（八度回折）。

    Parameters
    ----------
    lo, hi : int
        音域下界/上界（MIDI 音高，闭区间）。
    """

    def __init__(self, lo, hi):
        if isinstance(lo, bool) or not isinstance(lo, int):
            raise RangeError("lo 必须是整数 MIDI 音高")
        if isinstance(hi, bool) or not isinstance(hi, int):
            raise RangeError("hi 必须是整数 MIDI 音高")
        if lo > hi:
            raise RangeError("音域下界 lo 不能大于上界 hi")
        self.lo = lo
        self.hi = hi
        self._folded = []

    def fold(self, midi):
        """把单个 MIDI 音高按八度回折进音域 [lo, hi]。

        只做整八度（12 半音）平移，因此音级 midi % 12 保持不变。
        当音域宽度不足一个八度、无法仅靠八度平移落入时，再钳制到
        最近的音域边界（确定性兜底）。

        Returns
        -------
        int
        """
        lo = self.lo
        hi = self.hi
        if midi < lo:
            folded = midi + ((lo - midi) // _OCTAVE) * _OCTAVE
            if folded < lo:
                folded += _OCTAVE
            if folded > hi:  # 窄音域兜底
                folded = lo
        elif midi > hi:
            folded = midi - ((midi - hi) // _OCTAVE) * _OCTAVE
            if folded > hi:
                folded -= _OCTAVE
            if folded < lo:  # 窄音域兜底
                folded = hi
        else:
            folded = midi
        return folded

    def apply(self, notes, semis):
        """对音符序列整体移调 semis 个半音并做音域钳制。

        Parameters
        ----------
        notes : 可迭代的 int
            MIDI 音符序列，每个音符必须落在构造音域 [lo, hi] 内，
            序列不能为空。
        semis : int
            移调半音数（可为负，0 表示恒等）。

        Returns
        -------
        list[int]
            移调后的音符列表（新列表，不修改输入）。
        被回折的音符下标随后可通过 folded() 获取。
        """
        if isinstance(semis, bool) or not isinstance(semis, int):
            raise TransposeError("移调量 semis 必须是整数半音数")

        result = []
        folded_marks = []
        lo = self.lo
        hi = self.hi
        count = 0
        for note in notes:
            if isinstance(note, bool) or not isinstance(note, int):
                raise ValueError("音符必须是整数 MIDI 音高")
            if note < lo or note > hi:
                raise ValueError("音符 %d 超出音域 [%d, %d]" % (note, lo, hi))
            shifted = note + semis
            out = self.fold(shifted)
            if out != shifted:
                folded_marks.append(count)
            result.append(out)
            count += 1

        if count == 0:
            raise ValueError("音符序列不能为空")

        self._folded = folded_marks
        return result

    def folded(self):
        """返回最近一次 apply 中被八度回折的音符下标列表。"""
        return list(self._folded)
