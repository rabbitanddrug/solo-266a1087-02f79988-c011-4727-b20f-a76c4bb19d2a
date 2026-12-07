# 划痕质检单机训练演练（FastAPI）

质检员发现划痕样本标错时可以**整批更正标签**（任一无效则整批退回），训练员通过
API **逐批开训**；服务在后台**预取**后续批次。每批训练以**取走该批时刻**的标签为
准，取走后标签即冻结入档；一整轮按原始顺序用完所有样本，每条只用一次。

## 关键设计：标签快照 vs. 预取

```
            时间轴 ──────────────────────────────────────────────►
预取线程    [读批1特征........慢盘........完成]      ← 预取只读“特征”，不带标签
质检员                    └─ POST /corrections（立即生效，不等预取）
训练员                                       └─ POST /train/next-batch
                                               等预取完成 → 此刻快照标签 → 训练
```

- **预取不携带标签**：后台预取只从（模拟的慢）磁盘读特征向量；标签永远来自内存
  中的 `LabelStore`。
- **取批时快照**：`POST /train/next-batch` 等到该批特征后，才在锁内快照该批样本
  的当前标签。因此**更正前发出、更正后才到达的预取**不会带来旧标签——它根本不含
  标签。
- **取走后冻结**：快照随批次记录写入 `/metrics/batches`，之后的更正不改写历史，
  只影响尚未取走的批次。
- **更正不等预取**：`/corrections` 只操作标签存储，与预取线程零交互（演示中
  36ms 返回 vs 1000ms 盘延迟）。
- **整批原子更正**：批次内任一项无效（未知样本、非法标签值、批内重复样本）→
  整批 422 退回，一项都不应用。
- **一轮一遍**：每轮按文件原始顺序消费全部样本，每条恰好训练一次；用完后返回
  409，`POST /train/reset` 开启新一轮（顺序不变）。

## 启动

```bash
docker compose up --build      # 服务监听 :8000，READ_DELAY_MS=1000 模拟慢盘
./examples/demo.sh             # 完整演示：慢预取期间更正标签（需 jq）
./examples/diagnose.sh         # 诊断 API 可运行示例：单条曲线 + 更正后回查（需 jq）
```

本地开发（不用 Docker）：

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
READ_DELAY_MS=1000 .venv/bin/uvicorn app.main:app --port 8000
.venv/bin/python -m pytest tests/ -v     # 23 个测试：13 个关键流程 + 10 个诊断
```

## API 一览

| 方法/路径 | 角色 | 说明 |
|---|---|---|
| `GET /health` `/config` | - | 存活与运行参数 |
| `GET /samples` | - | 样本顺序 + 当前标签 + 标签版本 |
| `GET /labels/{sample_id}` | - | 单条样本当前标签 |
| `POST /corrections` | 质检员 | 整批原子更正；任一无效 → 422 整批退回 |
| `POST /train/next-batch` | 训练员 | 取下一批并训练；返回本批实际用标签、等批时间、loss；轮尽 → 409 |
| `POST /train/reset` | 训练员 | 开启新一轮（原顺序、每条一次） |
| `GET /train/status` | - | 轮次/进度/在途预取 |
| `GET /metrics/batches` | - | 每批实际用到的标签、标签版本、等批时间、loss |
| `GET /metrics/reads` | - | 每条样本的读盘次数（跨轮累计） |
| `GET /diagnostics/available` | - | 可查诊断的 `(轮次, 批号)` 索引（与 `/metrics/batches` 同坐标） |
| `GET /diagnostics/batches/{epoch}/{batch_index}` | - | 整批冻结诊断：全部样本的逐检查点 CE、共享权重轨迹、特征快照、末点均值对账 |
| `GET /diagnostics/batches/{epoch}/{batch_index}/samples/{sample_id}` | 训练员 | **单条选查**：当时用的标签 + 首步更新前与每步更新后的单样本交叉熵曲线；等价查询式 `GET /diagnostics/sample?epoch=&batch_index=&sample_id=` |
| `GET /model` | - | 分类器权重（逻辑回归，numpy 实现） |

### 诊断 API：批次 loss 下降时，某条划痕样本的 loss 是否升高

训练以**整批 8 条样本共享一套权重**做 25 步梯度更新。每批训练时，分类器在
**首步更新前**（沿用上一批结束时的权重）以及**每一步整批更新后**各记录一次
每条样本的交叉熵（共 `INNER_EPOCHS + 1` 个检查点），连同取批时刻的标签、
标签版本、当时读到的特征向量和每点共享权重一起冻结入诊断存储。因此：

- **只查一条也反映整批训练的权重变化**：单样本曲线是真实联合更新轨迹的
  投影——每个检查点的 CE 都是该样本在“用全批梯度更新后的共享权重”下算出的，
  不存在按单条样本单独训练/重算的路径。`tests/test_diagnostics.py` 用冻结的
  特征与权重独立重放整批 SGD，逐点核对全部 CE 与权重。
- **末点对账**：整批全部样本末点 CE 取均值、按批次记录的同一精度（6 位小数）
  舍入，必须等于 `/metrics/batches` 里该批的 `loss`。批次诊断响应的
  `endpoint_reconciliation.matches_batch_record` 给出布尔结论。
- **出现即可查**：诊断工件在批次记录写入 `/metrics/batches` **之前**落库，
  所以批次一旦出现在 `/metrics/batches` 就一定能查。
- **历史原样保留**：诊断工件只写一次、之后不变。更正标签、改写
  `data/samples.jsonl`（含特征）、`POST /train/reset` 开新轮，都不影响旧曲线；
  新轮次产生新的 `(epoch, batch_index)` 键。测试覆盖三种变更后的逐字节回查。
- **只读且不阻塞训练**：诊断端点只读冻结存储，不获取训练锁/分类器锁；
  查询期间 `POST /train/next-batch` 可继续（有并发轮询测试）。

```bash
# 单条选查：第 2 轮（reset 后轮次 +1）第 1 批（零基 batch_index，含 s0014）
curl -s localhost:8000/diagnostics/batches/2/1/samples/s0014 | jq '{
  label_used, label_version,
  curve: [.curve[] | {step, point, cross_entropy}],
  endpoint: {cross_entropy, batch_record_loss, matches_batch_record}
}'

# 等价的查询参数形式（便于按“轮次/批号/样本编号”直接拼 URL）
curl -s 'localhost:8000/diagnostics/sample?epoch=2&batch_index=1&sample_id=s0014' | jq -c '{label_used, points: (.curve|length)}'

# 整批诊断 + 末点均值对账
curl -s localhost:8000/diagnostics/batches/2/1 | jq '.endpoint_reconciliation'

# 可查坐标索引
curl -s localhost:8000/diagnostics/available | jq .
```

**查不到时的结构化原因**（HTTP 404，体含 `error`/`reason`）：

| `error` | 含义 |
|---|---|
| `batch_not_completed` | 该轮该批尚未训练完成（不在 `/metrics/batches`）；响应附 `current_progress` 与已完成批次 |
| `batch_index_out_of_range` | 批号超出 `0..n_batches-1`；附 `valid_batch_indexes` |
| `epoch_not_started` | 轮次尚未开始（当前轮次更小） |
| `batch_not_taken_in_past_epoch` | 旧轮在取到该批前被 `reset` 放弃 |
| `sample_not_in_batch` | 批次已完成但该样本不在其中；附 `batch_sample_ids` 与该样本在各轮各批的 `sample_locations` |
| `unknown_sample` | 样本编号不在加载的数据集中 |

**实测示例**（`READ_DELAY_MS=1000`、默认 `LR=0.5`、`INNER_EPOCHS=25`，全新
容器状态下运行 `./examples/diagnose.sh`）：内置错标样本 `s0014` 当时标签为
`1`（实为看起来偏“好件”的特征），它所在批次的均值 loss 降到 `0.370973`，
而 `s0014` 自身的 CE 沿 26 个检查点从 `1.0301` 单调升到 `1.9300`——正是
“整批 loss 下降、某条划痕样本 loss 升高”的告警场景；脚本随后把 `s0014`
更正为 `0`，回查旧响应逐字节不变。更正后开新轮重训同批，`s0014` 的 CE 则
从 `0.3128` 单调降到 `0.0516`，批次 loss 为 `0.050265`，两轮旧曲线均仍可查。

### 示例

```bash
# 整批更正（原子）
curl -X POST localhost:8000/corrections -H 'Content-Type: application/json' \
  -d '{"corrections": [{"sample_id": "s0014", "label": 0},
                        {"sample_id": "s0045", "label": 1}]}'

# 取下一批训练（标签以取走时刻为准）
curl -X POST localhost:8000/train/next-batch

# 查看每批实际用到的标签与等批时间
curl localhost:8000/metrics/batches | jq '.batches[] | {batch_index, labels_used, wait_ms}'
```

## 配置（环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `DATASET_PATH` | `data/samples.jsonl` | 内置带标签样本文件（64 条，含 2 条故意标错：s0014、s0045） |
| `BATCH_SIZE` | `8` | 每批样本数 |
| `PREFETCH_DEPTH` | `2` | 后台预取的批数 |
| `READ_DELAY_MS` | `500`（compose 中 1000） | 模拟慢盘：每批读取延迟 |
| `LR` / `INNER_EPOCHS` | `0.5` / `25` | 分类器学习率 / 每批梯度步数 |

## 目录

```
app/            FastAPI 应用（main 路由 / service 编排 / label_store / dataset / classifier / metrics / diagnostics）
data/           内置样本文件 samples.jsonl（scripts/generate_dataset.py 生成，可复现）
examples/       demo.sh 更正-预取演示；diagnose.sh 诊断 API 可运行示例
tests/          pytest 关键流程测试（test_flows.py）与诊断测试（test_diagnostics.py，共 23 个）
Dockerfile / docker-compose.yml
```

## 已知限制

- 单机单进程演练：标签存储、指标与**诊断曲线**都在内存，重启即丢失（进程存活期间，
  更正标签、改样本文件、开新轮都不会改写旧曲线）。
- `reset` 时旧轮次在途预取会被丢弃（其读盘次数仍如实计入），不会混入新轮次；
  旧轮已完成批次的诊断曲线不受影响。
- 读盘次数为跨轮累计值；每轮每条样本预取一次，被丢弃的预取也会计数。
- 分类器是教学用逻辑回归，不评估精度指标（loss 随批返回，可自行观察收敛）。
- 诊断 CE 与批次 loss 一样对 sigmoid 概率做 `[1e-9, 1-1e-9]` 裁剪；检查点权重
  为训练当时的完整浮点值，API 未做 6 位舍入（`/model` 的权重视图才舍入）。
