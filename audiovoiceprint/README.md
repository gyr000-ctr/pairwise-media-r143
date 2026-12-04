# audiovoiceprint

## 题面（可直接粘贴）

声纹指纹（频谱哈希 + 峰值对 + 倒排索引）。约束：必须按频谱峰值对生成哈希并建倒排索引，查询结果与暴力比对一致（≤1e-12）；哈希必须按（f1,f2,dt）量化且可复现（可测）；候选必须按命中数降序且同数按时间稳定（可测）；同一指纹重复插入必须去重（可测）；1 万指纹不超过 600 ms；非法量化参数与非法查询可区分报错。 工作目录为仓库内的 audiovoiceprint/。 验收：cd audiovoiceprint && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiovoiceprint && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
