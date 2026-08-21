# Runtime Risk Register（RTR）— compression-ascend workbench

按 vllm-ascend-debugging 技能 §4.6 建立：**模拟覆盖不了的东西逐项登记，随代码交付**。
每条写明：为什么模拟覆盖不了 / 真机验证方法 / fail-soft 兜底。配套文件：
`step_driver.py`（L2 步骤驱动）、`invariants`（见 step_driver 模块头 I1-I4）、
`suite/real_machine/probe_seams.py`（真机 seam 探针，`KV_ASCEND_TEST_REAL=1` 运行）。

## 通用条目（模拟固有边界）

| # | 风险 | 为什么模拟覆盖不了 | 真机验证方法 | fail-soft 兜底 |
|---|---|---|---|---|
| R1 | CANN/FA 算子数值差异（softmax、融合注意力） | L2 驱动只验证块/槽/可见集，不算注意力数值 | 真机 A/B：压缩前后 logits/生成对比（精度对照清单） | 压缩是近似，不改变 kernel 路径；press 打分失效时退化为 streaming 保留 |
| R2 | cudagraph/ACL graph 捕获与回放 | 离线无图捕获；hook 在编译期可能被追踪进图（技能 §0.0 哲学二） | 真机 `FULL_DECODE_ONLY` 下跑通 + 心跳 seam 计数 | 评分/触发全部走 worker 侧非编译期路径；hooks 仅 eager prefill 武装（`enforce_eager`） |
| R3 | 流/同步竞态（`.item()` 同步、异步拷贝） | 模拟无设备流语义 | 长跑稳定性 + 性能基线 | 热路径不 `.item()`；块表改写先于 `commit_block_table` |
| R4 | 前缀缓存 hash 交互（`block_hash` 身份） | 模拟不实现 prefix-cache 表 | 真机开 prefix caching 对照 | 回收前 `_maybe_evict_cached_block` 清身份；`--no-enable-prefix-caching` 可关 |
| R5 | MTP draft 一致性（跨 attend 主 KV、draft group 块表） | 模拟无 draft/target 双模型 | 真机 MTP 接受率 A/B（`KVPRESS_ASCEND_ALLOW_SPEC=1` 前必须做） | **spec-decode 安全门**：检测到投机解码默认整体跳过压缩（`_spec_gate_active`），见 `test_spec_decode_gate.py` |
| R6 | 性能（显存带宽、kernel 时长） | 模拟测不了性能 | 吞吐/首 token 延迟基线 | 压缩本身省显存；不做任何同步放大 |

## 布局/实现假设（本仓库代码的已知依赖）

| # | 风险 | 位置 | 真机验证 | 兜底 |
|---|---|---|---|---|
| R10 | kv_cache tensor 布局推断（4D/NZ 5D/3D 拍平） | `kvpress_ascend/core/kv_readers.py` | 真机 `kv_cache[layer].shape` 与推断一致 | 推断失败返回 None → Knorm 等 press 退化为无打分选择（warning 日志） |
| R11 | `input_batch.query_start_loc` 切片映射（SqueezeAttention 校准） | `squeezeattention_ascend/integration/layer_hooks.py` | 真机 eager prefill 下 scored_layers>0 | 无信号 → uniform 窗口（技能：退化路径必须有） |
| R12 | `scheduler_output.scheduled_cached_reqs` / `new_reqs` 字段名 | `integration/worker_patch.py` | 真机心跳日志核对 | 全部 `getattr` 防御；取不到就跳过该步 |
| R13 | `kv_cache_events` declared 字段的跨进程保真 | `core/events.py` | 真机事件数 == 期望 freed 数 | 动态属性回退 + 调度端 warning-skip |
| R14 | 块粒度压缩的精度损失（块内混合保留） | 各 press | 真机精度对照 | 保留块向上取整（`block_pad`），末尾块恒保留 |
| R15 | 并行编辑/双包共存（owner 语义） | 两包 integration | 真机同开两包心跳 | 各自独立状态；scheduler 端事件按包独立消费 |

## 保真度缺口声明（技能 §4.2：级别不足必须登记）

- L1 测试的 FakeBlockTable/FakeRunner 只覆盖 worker 路径使用的字段子集；`commit_block_table`
  的 CPU→GPU 拷贝语义未逐字段模拟（真机探针 `test_block_table_fields` 兜底）。
- L2 数值不变量（`test_l2_numerical_invariant.py`）验证**可见集 == 参考集**（集合语义，
  G29），但**不算注意力数值**；注意力数值进入 R1。
- `test_full_loop.py` 标注 L1：多步代理驱动 + 心跳日志断言，未复刻 vllm v1 完整时序
  （那部分由 L2 步骤驱动承担）。
- 真机 seam 探针（`suite/real_machine/`）需 `KV_ASCEND_TEST_REAL=1` 且真实环境
  （vllm==0.23.0 + vllm_ascend 已装）才运行；离线套件自动跳过。

## 真机核对清单（技能 §4.8）

- [ ] `python -m pytest` 全绿（离线 90 项 + 真机探针）
- [ ] `KV_ASCEND_TEST_REAL=1 python -m pytest suite/real_machine -q` 全绿
- [ ] 心跳：每次推理 `[kvpress-ascend][CORE]` / `[squeeze-ascend][CORE]` 出现且核心参数正确
- [ ] 压缩前后 logits/生成精度对照（无压缩基线 vs 压缩，误差可接受）
- [ ] 前缀缓存开启/关闭对照
- [ ] MTP 接受率对照（压缩关 vs `ALLOW_SPEC=1` 开）
- [ ] 长跑稳定性（≥1h，无 ACL 流错误/HCCL watchdog）
- [ ] 性能基线（吞吐/延迟/显存）
