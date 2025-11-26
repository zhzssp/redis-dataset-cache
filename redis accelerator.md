3. 实施路线（milestones）与测试计划
   ========================

Milestone 0 — 原型（1–3 天）
-----------------------

* 实现简单 List 模式 Producer（单进程） + Consumer（训练进程拉取 BRPOP）。

* Use numpy.tobytes + msgpack.

* Integrate into local training script; measure epoch time vs baseline.

Milestone 1 — Stream 模式 & Consumer Group（3–7 天）
-----------------------------------------------

* Implement `XADD` producer and `XREADGROUP` consumer.

* Implement ack, pending recovery (XCLAIM after idle_time).

* Flow control (high/low water marks).

Milestone 2 — Robustness & Multi-producer/consumer（1–2 周）
---------------------------------------------------------

* Add multiple producers, multiple consumers.

* Implement auto-trim and memory guard.

* Add simple manager to autoscale producers.

Milestone 3 — Compression & Optimization（1 周）
---------------------------------------------

* Add optional zstd compression.

* Add batch-level pipeline + Redis pipeline.

* Test large-batch throughput, measure serialization cost.

Milestone 4 — Deployment & Metrics（1 周）
---------------------------------------

* Deploy Redis (cluster) + Prometheus exporter + Grafana dashboard.

* Add end-to-end benchmarks, GPU utilization, queue latency.

Benchmark Plan
--------------

* Baseline: native DataLoader (num_workers=8, pinned memory) → measure epoch time, GPU utilization.

* Test 1: Redis List prefetch (one producer) → measure improvement.

* Test 2: Redis Stream + multiple producers → measure stability & throughput.

* Metrics: epoch time, samples/sec, GPU utilization (%), mean queue latency, memory usage.
