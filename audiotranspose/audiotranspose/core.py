"""audiotranspose 核心 API（初始未实现，仅标准库）。"""


class Transpose:
    def __init__(self, lo, hi):
        """构造"""
        raise NotImplementedError

    def apply(self, notes, semis):
        """移调"""
        raise NotImplementedError

    def fold(self, midi):
        """回折"""
        raise NotImplementedError
