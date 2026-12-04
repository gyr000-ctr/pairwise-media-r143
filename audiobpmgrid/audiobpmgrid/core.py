"""audiobpmgrid 核心 API（初始未实现，仅标准库）。"""


class BpmGrid:
    def __init__(self, lo, hi):
        """构造"""
        raise NotImplementedError

    def beats(self, samples):
        """拍点"""
        raise NotImplementedError

    def grid(self, samples):
        """网格"""
        raise NotImplementedError
