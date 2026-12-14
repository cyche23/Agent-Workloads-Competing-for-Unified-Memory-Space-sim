# 仿真测试清单与维护约定

本次整理前有 11 个测试模块、119 个用例，整理后为 10 个模块、115 个用例。
按当前仿真行为组织测试，保留现有功能覆盖和最小兼容覆盖；没有整份已失效的测试模块。

## 模块清单

| 模块 | 整理前 → 后 | 核心职责 |
| --- | ---: | --- |
| `test_engine.py` | 37 → 36 | 内存容量与账本、固定分区、全局 LRU、FIFO 与驻留命中、并行回收、Belady 排序及预测隔离 |
| `test_inference.py` | 19 → 18 | 合并原 `test_timing.py`（7）与 `test_mixed_batch.py`（12）：资源计时、分块与混批、前缀重算、快照恢复、下界与时间守恒 |
| `test_never_used_kv.py` | 12 → 12 | 无用 KV 分类、尾部与前缀回收、占用积分、实际释放计量、Oracle 动作回放 |
| `test_offline_oracle.py` | 7 → 7 | 搜索与回放一致性、并行回收、部分驱逐、固定分区择优、不完整结果、小规模穷举及 CP-SAT 下界 |
| `test_trace.py` | 10 → 10 | trace 导入、工具关联与时间并集、内存证据、前缀、类别筛选与数据契约校验 |
| `test_sampling.py` | 8 → 7 | 配额、可复现抽样、筛选、指纹、真实配方、dry-run 与相对路径 |
| `test_experiment.py` | 11 → 10 | 配置、运行计划、串并行一致性、失败与输出目录保护、统一 CLI 集成与 Belady 报告 |
| `test_memory_plot.py` | 5 → 5 | 事件时间线、检查点排队、按时间加权的区间均值、旧日志与非法输入 |
| `test_latency_plot.py` | 2 → 2 | 已完成 trace 等权时延、配方分面与跨运行合并 |
| `test_throughput_plot.py` | 8 → 8 | 推理／工具吞吐、零值与缺失值、日志完整性、配方分面、绘图输出 |

`support.py` 只放公共夹具，不含测试：资源计时模型、三种显式命名的 Profile、仓库路径和小型实验配置。
`replay_profile` 用于混批，`memory_profile` 用于内存回收，`serial_profile` 用于易于手算的串行实验；场景差异通过参数覆盖。
测试模块之间不互相导入。

## 合并与删除映射

| 原测试／断言 | 处理及保留位置 |
| --- | --- |
| `test_timing.py` 的资源公式测试 | 原断言迁入 `test_inference.ResourceTimingTests` |
| `test_timing.py` 的分块、完整缓存、逐块重算测试 | 原断言迁入 `test_inference.InferenceReplayTests`，统一执行批次与时间守恒检查 |
| `test_mixed_batch.py` 的调度、重算、恢复与预测测试 | 迁入 `InferenceReplayTests`；混批重叠的下界回归保留在 `InferenceBoundTests` |
| `test_analytic_and_cp_sat_bounds_are_below_replay` | 合入 `InferenceBoundTests.test_bounds_and_conservation_across_shapes`：保留标定模型场景及六组合成形状，用 `subTest` 分辨；有 CP-SAT 时验证两类模型的下界 |
| `test_replay_is_deterministic` | 删除重复场景；shared／Belady 的结果与事件确定性由 `test_global_reclaims_overlap_and_admit_in_completion_order` 覆盖，离线 Oracle 由 `test_oracle_search_and_replay_support_overlapping_reclaims` 覆盖 |
| `test_cli_runs_real_traces_using_only_configuration_and_paths` 与 `test_real_mixed_cli_reuses_arrivals_across_all_policies` | 合为 `ExperimentTests.test_cli_runs_mixed_workloads_with_shared_arrivals_across_all_policies`：真实混合配方、多并发、自动 workers、五种策略、产物与事件完整性、逐策略相同任务及来源字段、报告指纹 |
| `test_removed_oracle_flags_report_a_usage_error` | 删除：只验证已移除参数的迁移行为；当前 CLI 必填参数检查仍保留 |
| 旧吞吐率字段、独立重算指标、旧配置 `sources` 字段“不再存在”的断言 | 删除迁移期断言；仍验证资源计时必填、当前配置输出、重算量、GPU 服务时间及利用率 |
| 各文件重复的 Profile／实验配置构造 | 收入 `support.py`，保留原参数值；删除无调用方的引擎测试 Oracle 分支 |

仍支持的兼容行为继续保留：`Experiment` 配置简写、Trace v1 导入、旧内存日志的 `resident-only` 模式、无指纹绘图结果分组，以及省略释放字节字段的 Oracle 动作。

## 运行与验收

从仓库根目录运行全部测试：

```bash
python3 -m unittest discover -s tests -v
```

只运行一个模块时同样使用 discovery，例如：

```bash
python3 -m unittest discover -s tests -p 'test_inference.py' -v
```

基础测试使用标准库。`requirements-viz.txt` 的 matplotlib 启用绘图输出与布局测试；
`requirements-oracle.txt` 的 OR-Tools 启用 CP-SAT 专用测试及下界对照分支。
在已配置这些依赖的项目环境中运行同一命令即可覆盖可选路径；缺少依赖时保留明确的跳过提示。
验收报告应同时注明解释器、通过／跳过数量，避免把仅标准库运行视为已验证可选路径。

## 后续维护

- 同一行为的参数变化优先加入现有场景的 `subTest`；出现独立故障模式时再增加用例。
- 只有新增职责才增加模块；避免继续按功能迭代历史拆分同一执行路径。
- 核心账本、物理释放时序、恢复成本、预测隔离及确定性检查必须有明确归属。
- 删除或合并前先标出独有断言的去向；文件年龄、测试数量和删行比例不作为删除依据。
- 保持基础测试可独立运行，可选依赖不成为普通仿真的前置条件。
