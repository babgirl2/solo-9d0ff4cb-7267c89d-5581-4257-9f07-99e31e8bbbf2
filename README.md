# 连续组批 NumPy 小模型推理服务

一个用 FastAPI + 纯 NumPy 实现的固定批容量连续组批（continuous batching）推理服务。
推理工程师可以提交 `(prompt, seed, max_tokens)`，复现异常续写、查询结果或取消请求，
并通过 `/rounds` 查看近期每一轮批里有哪些请求。

## 目录结构

```
app/
  model.py    # 纯 NumPy 单隐藏层 tanh RNN（固定权重、128 词表、EOS 词元）
  engine.py   # 后台调度线程：固定容量组批、一轮一次批量前向、补位与取消
  main.py     # FastAPI 路由
scripts/
  verify.py   # 数值等价/独跑对比/取消补位/HTTP 冒烟 核对脚本（200+ 项断言）
```

## 启动

```bash
docker compose up --build
# 浏览器打开交互文档
open http://localhost:8000/docs
```

无 Docker 时：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

环境变量：`BATCH_CAPACITY`（默认 4）、`ROUND_INTERVAL`（每轮间隔秒，默认 0）。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/requests` | 提交 `{prompt, seed, max_tokens}`，返回请求 id 与初始状态（202） |
| GET | `/requests` | 全部请求摘要 |
| GET | `/requests/{id}` | 单个请求详情（状态、词元 id 与可读词元、停止原因） |
| POST | `/requests/{id}/cancel` | 取消；终态请求返回 409，未知 id 返回 404 |
| GET | `/rounds?limit=20` | 近期每轮：在批请求、抽样词元、是否采纳、结束/取消、补位情况 |
| GET | `/health` | 健康检查 |

`/rounds` 每轮的 `sampled` 与 `adopted` 覆盖该轮全部在批请求：`sampled[id]` 是
本轮抽到的候选词元，`adopted[id]` 表示它是否已采纳进该请求结果。取消在本轮结果
生效前受理时 `adopted[id] == false`，候选词元不会进入详情。请求详情里的
`last_round` 指向最近一次生效的轮次，状态、停止原因、`n_generated` 与词元列表
都出自该轮发布。

## 关键语义

- **一轮一次批量前向**：调度线程每轮把当前在批请求组装成 `(B, H)` 张量，
  对整批只调用一次 `TinyRNN.batch_forward`（两次 NumPy GEMM + softmax），
  再逐请求用各自独立的 `np.random.default_rng(seed)` 抽样。
- **独跑 == 混合组批**：模型权重由固定种子初始化，与请求种子隔离；每个请求
  的 RNG 只按自身生成轮次推进，GEMM 逐行计算不依赖同批其他行。因此相同
  `(prompt, seed, max_tokens)` 在容量 1 独跑、容量 N 混合组批、取消补位后
  产生完全相同的词元序列（由 `scripts/verify.py` 实测）。
- **固定容量与补位**：请求因 EOS、达到 `max_tokens` 或被取消而结束时，
  在该轮收尾立即从排队队列补位，下一轮生效；批大小永不超过 `BATCH_CAPACITY`。
- **原子发布**：批量前向与抽样在锁外完成，本轮“采纳的词元、隐状态、状态、
  停止原因、`/rounds` 记录、补位”在同一临界区内一次性生效。查询接口只返回
  该临界区内复制的不可变快照，所以轮次更新时轮询也不会先看到一个词元、
  随后又被撤回；`n_generated` 恒等于词元列表长度，二者与停止原因同源。
- **取消即终态**：取消只在轮次边界受理。排队中被取消的请求不进批、零词元；
  在批请求的取消若在本轮结果生效前受理，本轮候选词元被丢弃，只保留此前
  已生成的词元，状态直接置为 `cancelled`，同批其他请求照常推进；此后任何
  取消都返回 409，状态不可能再回到 `completed`。
- **前向期间可用**：批量前向不持引擎锁，前向期间仍可查询详情、查看轮次、
  提交取消。

## 核对

```bash
# 引擎级（无需起服务）：数值等价/独跑对比/取消补位/轮次边界查询一致性/前向期间取消
python scripts/verify.py
# 含 HTTP 冒烟与 HTTP 轮询跨轮次更新（先启动服务）
python scripts/verify.py http://127.0.0.1:8000
```

`scripts/demo.sh` 提供手工演示：提交 → 轮询 → 取消 → 查看 `/rounds`。
