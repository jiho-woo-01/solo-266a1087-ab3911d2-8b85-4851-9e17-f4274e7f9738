# Sampler API

面向多卡训练的分布式数据加载采样服务。训练换卡（rank 名单变化）后，各卡的数据加载器能从上次完成的位置继续取样，不重不漏。

技术栈：FastAPI + SQLite（WAL 模式），`docker compose up --build` 一键启动。

## 核心概念

| 概念 | 说明 |
| --- | --- |
| round | 一轮训练：有序且不重复的样本编号列表 + 每卡批量 + 初始 rank 名单 |
| generation | 一代 rank 名单。每次换组追加一代，记录 `base_offset`（换组时已消费的样本数） |
| step | 一步训练。第 `s` 步覆盖样本区间 `[base + s·step_size, base + (s+1)·step_size)`，`step_size = 每卡批量 × rank 数` |
| batch | 一步内按名单顺序给每个 rank 切一段 `batch_size` 的样本；末步允许短批或空批 |

关键设计：

- **确定性切分**：批次完全由 `(base_offset, step_size, batch_size, rank 序号, step)` 决定，因此同组重领必得原批、服务重启后仍可续领原批，无需为每个批次落库。
- **O(1) 换组**：换组只是插入一行新 generation（`base_offset = 已消费样本数`），不扫描剩余样本，耗时不随剩余样本数增长。旧组的未完成/预取批次自然作废——确认时携带的 generation 与当前不符即不计入。
- **乱序确认、连续推进**：确认持久化在 `confirmations` 表，进度（`completed_steps`）只跨过"全组连续收齐确认"的步，在同一事务内推进，重启不丢。
- **并发安全**：写路径走 `BEGIN IMMEDIATE` 事务串行化，确认推进与换组不会互相踩。

## 启动

```bash
docker compose up --build
# 服务监听 8000 端口，SQLite 数据落在 named volume sampler-data 中，重启保留
```

本地开发：

```bash
pip install -r requirements-dev.txt
DB_PATH=./sampler.db uvicorn app.main:app --reload
pytest                 # 运行测试
```

## API

### 提交一轮训练

`POST /rounds`

```json
{
  "round_id": "epoch-1",          // 可选，缺省自动生成
  "samples": [101, 102, 103],     // 有序、不重复；重复返回 400
  "batch_size": 4,                // 每卡批量
  "ranks": ["w0", "w1"]           // rank 名单（顺序即分配顺序）
}
```

### 领取批次（可预取、可重领）

`POST /rounds/{round_id}/steps/{step}/fetch`，body `{"rank": "w0"}`

返回该 rank 在该步的样本及当前 `generation`（确认时需回传）。任意未完成的步都可预取；同组重领返回同一批。

### 确认一步

`POST /rounds/{round_id}/steps/{step}/confirm`，body `{"rank": "w0", "generation": 0}`

- 幂等：重复确认返回 `"duplicate": true`；
- 乱序到达也接受，但进度只连续推进；
- 旧 generation 的迟到确认返回 `{"counted": false, "reason": "stale_generation"}`，不计入进度。

### 换组（提交新名单）

`PUT /rounds/{round_id}/group`，body `{"ranks": ["n0","n1","n2"], "batch_size": 8}`（`batch_size` 可选，缺省沿用）

从已完成位置重分，返回新一代的状态。已完成的轮次再换组返回 409。

### 查询进度

`GET /rounds/{round_id}` → 当前 generation、`completed_steps`、`last_completed_step`、`consumed_samples`、`remaining_samples`、`completed` 等。

## 典型交互流程

```bash
# 1. 提交一轮：25 个样本，每卡批量 4，两卡
curl -X POST localhost:8000/rounds -H 'Content-Type: application/json' -d \
  '{"round_id":"epoch-1","samples":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24],"batch_size":4,"ranks":["w0","w1"]}'

# 2. 各 rank 分步领取（step 0：w0→[0..3]，w1→[4..7]），可预取 step 1
curl -X POST localhost:8000/rounds/epoch-1/steps/0/fetch -d '{"rank":"w0"}' -H 'Content-Type: application/json'

# 3. 完成后确认（可乱序）
curl -X POST localhost:8000/rounds/epoch-1/steps/0/confirm -d '{"rank":"w0","generation":0}' -H 'Content-Type: application/json'

# 4. 换卡：提交新名单，从已完成位置继续
curl -X PUT localhost:8000/rounds/epoch-1/group -d '{"ranks":["n0","n1","n2"]}' -H 'Content-Type: application/json'
```

## 项目结构

```
app/
  main.py        # FastAPI 路由与核心逻辑（切分、确认推进、换组）
  db.py          # SQLite 连接与 schema
tests/
  test_sampler.py
Dockerfile
docker-compose.yml
requirements.txt / requirements-dev.txt
```
