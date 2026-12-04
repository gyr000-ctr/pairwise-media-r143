# audioquantize

## 题面（可直接粘贴）

音符量化（网格吸附 + 最短时值钳制 + 重叠消解）。约束：必须把事件起点与时长吸附到网格，吸附后位置与解析式 ≤1e-12；时长不得短于最短时值（可测）；同轨重叠事件必须按后到者压缩（可测）；量化前后事件数必须一致（≤1e-12）；全吸附后事件必须两两不重叠（逐对可测）；10 万事件不超过 500 ms；非法网格与非法最短时值可区分报错。 工作目录为仓库内的 audioquantize/。 验收：cd audioquantize && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audioquantize && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
