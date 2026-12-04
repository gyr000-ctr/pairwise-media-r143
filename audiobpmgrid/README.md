# audiobpmgrid

## 题面（可直接粘贴）

BPM 网格（拍点检测 + 网格对齐 + 相位锁定）。约束：必须检测拍点并用最小二乘拟合周期网格，网格周期与解析式 ≤1e-9；拍点必须对齐到网格且残差单调随迭代下降（可测）；相位必须锁定到最强拍点（可测）；BPM 减半/倍频必须可区分且优先取拟合残差小者（可测）；100 万样本不超过 900 ms；非法 BPM 范围与非法样本率可区分报错。 工作目录为仓库内的 audiobpmgrid/。 验收：cd audiobpmgrid && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiobpmgrid && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
