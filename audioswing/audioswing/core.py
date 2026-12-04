"""audioswing 核心 API（初始未实现，仅标准库）。"""


class Swing:
    def __init__(self, grid, ratio):
        """构造"""
        raise NotImplementedError

    def position(self, i):
        """位置"""
        raise NotImplementedError

    def apply(self, events):
        """量化"""
        raise NotImplementedError
