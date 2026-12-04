"""audiovoiceprint 核心 API（初始未实现，仅标准库）。"""


class VoicePrint:
    def __init__(self, bands, dt_bins):
        """构造"""
        raise NotImplementedError

    def index(self, samples, label):
        """建索引"""
        raise NotImplementedError

    def query(self, samples):
        """查询"""
        raise NotImplementedError
