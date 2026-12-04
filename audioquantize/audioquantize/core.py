"""audioquantize 核心 API（初始未实现，仅标准库）。"""


class Quantize:
    def __init__(self, grid, min_dur):
        """构造"""
        raise NotImplementedError

    def snap(self, events):
        """吸附"""
        raise NotImplementedError

    def resolve(self, events):
        """消解"""
        raise NotImplementedError
