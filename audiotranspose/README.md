# audiotranspose

## 题面（可直接粘贴）

移调（音级映射 + 音域钳制 + 调性保持）。约束：必须按半音数移调并做音域钳制，移调后音高与解析式 ≤1e-12；超出音域必须按八度回折并标记（可测）；同调性下移调不改变音级差（可测）；移调 0 时恒等（≤1e-12）；10 万音符不超过 400 ms；非法移调量与非法音域可区分报错。 工作目录为仓库内的 audiotranspose/。 验收：cd audiotranspose && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiotranspose && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
