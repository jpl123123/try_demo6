# compression-ascend-tests（vllm-ascend 集成工作台测试套件）

按 **vllm-ascend-debugging** 技能（`~/.dsh/skills/vllm-ascend-debugging`）方法论的
分级测试插件 + 套件：**自带 runner（无 pytest 依赖）**、**保真度分级（L0/L1/L2）**、
**步骤驱动复刻 vllm v1 时序**、**端到端数值不变量（一票否决级）**、**运行时风险登记（RTR）**、
**真机 seam 探针**。面向两个适配包（`kvpress-ascend`、`SqueezeAttention-ascend`）
在 vllm-ascend v0.23.0 上的 runtime error 降级与整体调度。

## Tests 工具（自带 runner，无 pytest 依赖）

```bash
cd compression-tests
/opt/anaconda3/bin/python run_tests.py                  # 全量（离线 90 项）
/opt/anaconda3/bin/python run_tests.py --suite runtime_errors
/opt/anaconda3/bin/python run_tests.py --suite scheduling
/opt/anaconda3/bin/python run_tests.py --level L2
/opt/anaconda3/bin/python run_tests.py --list
```

runner 内建最小 pytest 兼容层（`raises`/`mark`/`fixture`/`monkeypatch`/`caplog`），
同一批测试在装有 pytest 时也可直接用 `pytest -q` 跑。**技能 §4.4b 卫生**已内置：
每个测试前清空本包全部 env 旋钮、每测试独立 monkeypatch 并还原、模块级状态不跨测试。

各包自检 CLI（技能 §2.4 交付形态）：

```bash
python -m kvpress_ascend.simulate --suite              # 该包自带 tests（21 项）
python -m squeezeattention_ascend.simulate --suite
```

## 保真度分级（技能 §4.2，每个测试文件头部标注）

| 级别 | 覆盖 | 模块 |
|---|---|---|
| L0 纯逻辑 | press 校验/退化、KMeans 退化与预算守恒、KV 布局推断 | `runtime_errors/*`（部分） |
| L1 API-surface mock | 块表改写故障注入、事件传输、hook 失败、prefill/decode/多请求/多组/回收/spec 门 | `runtime_errors/*` + `scheduling/*`（除 L2） |
| L2 行为仿真 | 步骤驱动复刻 vllm v1 时序 + 端到端数值不变量（I1-I4） | `scheduling/test_l2_numerical_invariant.py` |
| L3 真机 seam 探针 | 真实 vllm/vllm_ascend 安装上的补丁缝验证 | `real_machine/probe_seams.py`（`KV_ASCEND_TEST_REAL=1`） |

## L2 步骤驱动与不变量（技能 §4.4/§4.5）

`step_driver.py` 复刻每步时序：步前布局快照 → 调度器块增长 → forward 写 KV
（物理缓存槽 + 稠密参考）→ 压缩锚点（本步压缩只影响下一步视图）→ 最后更新
num_computed（sample_tokens 时序）。不变量注册表：

- **I1** 无补丁冒烟：未压缩时可见集 == 全部已写 token（mock 保真冒烟，G24）
- **I2** 压缩后：可见集 ==（步前快照 kept 块覆盖的 token）∪（快照后新写 token）
- **I3** 最新数据恒可见
- **I4** 行内无全未写块；集合语义比较（G29）

## 风险登记

`RISK_REGISTER.md`（技能 §4.6）：CANN 算子数值、cudagraph 捕获、流/同步竞态、
前缀缓存 hash、MTP draft 一致性、性能、布局推断假设、保真度缺口声明 + 真机核对清单。

## 目录

```
compression-tests/
├── run_tests.py           # tests 工具：自带 runner + pytest 兼容 shim + env 卫生
├── step_driver.py         # L2 步骤驱动 + I1-I4 不变量实现
├── RISK_REGISTER.md       # 运行时风险登记 + 真机核对清单
├── plugin.py / conftest.py# pytest 兼容层（可选用）
├── suite/
│   ├── runtime_errors/    # 6 个模块：失败模式必须降级不崩溃
│   ├── scheduling/        # 8 个模块：prefill/decode/多请求/多组/回收/竞态/L2 不变量/spec 门
│   └── real_machine/      # 真机 seam 探针（KV_ASCEND_TEST_REAL=1）
└── README.md
```
