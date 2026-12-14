# 统一内存 Agent workload 仿真

用 Agent 多轮轨迹重放单台统一内存设备上的本地推理与工具执行。比较固定分区、同预算共享池 LRU、同预算 Belady、同预算全轨迹 oracle 和宽预算诊断组，衡量内存排队、KV 重算、工具恢复与端到端表现。

## 运行

需要 Python 3.10 或更新版本。默认仿真和解析时延下界使用标准库。系统参数入口为 [experiment_config.py](experiment_config.py)，数据来源与采样配方独立保存在 [workloads/](workloads/)，样例使用仓库中的 [trace/](trace/)。
运行单元测试
```bash
python3 -m unittest discover -s tests -v
```
测试模块职责、精简映射和维护约定见 [tests/README.md](tests/README.md)。

运行仿真
```bash
sim_run_dir="results/sim-$(date +%Y%m%d-%H%M%S)"
python -m sim run --config experiment_config.py --workload workloads/balanced.py --out "$sim_run_dir" --quick

```

仿真仅运行 `burst`：每个 workload 的所有任务在时刻 0 同时到达。每次运行指定一个新目录。完整运行覆盖 `concurrency` 与 `seeds` 的所有组合；加上 `--quick` 时只使用第一个 seed，并跳过完整矩阵验收。搜索预算保持配置值；需要更短的试跑时，在配置文件中降低 `oracle.rollouts`。每进入一个 workload 会打印进度，`status.json` 记录执行状态。

## 配置与运行计划

`run` 必须指定 `--config`、`--workload`、`--out`，可选 `--quick` 与 `--dry-run`。系统参数放在 `CONFIG = RunConfig(...)` 中，workload 文件导出 `WORKLOAD = WorkloadConfig(...)`：

| 配置分组 | 内容 |
| --- | --- |
| `experiment` | `Experiment`：设备标定、并发度、seed 和固定分区比例 |
| `oracle` | `OracleConfig`：`rollouts=512`、`bound="analytic"`、`solve_s=20` |
| `execution` | `ExecutionConfig`：`workers=None` 表示自动选择最多 8 个进程，并限制到实际 workload 数量；`workers=1` 为串行 |

CLI 与 Python API 使用同一套默认值和校验。仍支持 `CONFIG = Experiment(...)` 简写，Oracle 和执行配置使用默认值。旧配置必须把 `Experiment.sources` 移入独立 workload 文件；旧命令需要增加 `--workload`，原来的顺序轮转采样已删除。旧命令中的 `--offline-oracle` 已删除；`--oracle-rollouts`、`--oracle-bound`、`--oracle-solve-s` 分别迁入 `oracle` 的同名字段，`--oracle-workers` 迁入 `execution.workers`。

开始搜索前会保存生效的 `config.json`、归一化的 `traces.json`、到达清单 `workloads.json` 和运行计划 `plan.json`。计划记录模式、`burst` 场景、实际进程数、workload 数、最终回放数和搜索回放上限。搜索失败时这些输入仍然保留。当前样例完整矩阵有 9 个 workload、90 次最终回放；quick 有 3 个 workload、30 次最终回放。

### Jetson 推理计时

所有推理统一使用算力/访存瓶颈计时模型，`Profile.resource_timing` 为必填项，不接受 `None`；已删除 `prefill_tps`、`decode_tps`。默认配置加载 [AGX Orin MAXN、Qwen3-1.7B BF16 标定](sim/data/orin_timing.json)。`Profile.resource_timing` 包含模型权重、稠密参数量、attention 几何及有效算力和带宽系数。`compute_scale` 和 `bandwidth_scale` 是相对参考设备的倍率。换模型时用 `model=ModelGeometry(...)` 给出新模型数据，并设置 `Profile.kv_bytes_per_token`。`static_gib` 仍用于确定统一内存预算。设备倍率、模型或 KV 格式变化，以及超出实机校准范围的形状，会标为外推并继续重放。

Prefill 按 FIFO 分配全批 `prefill_chunk_tokens`（默认 2048）个 token 的预算，重算与新增 prompt 共同消耗该预算。丢失前缀的请求与普通 prefill 共用队列；同请求可以在一个 chunk 内先重算，再接续新增 prompt。每批优先选 prefill，再用 decode 请求补齐 `max_batch` 的剩余名额。未完成请求返回各自队尾，新到达请求在下个批次边界参与调度；prefill 持续满批时 decode 等待。

含 prefill 的批次仅按 prefill 成员估计耗时，计入权重读取、稠密计算、因果 attention、缓存前缀 tile 和完成首 token 的请求数。混批中的每个 decode 请求同步推进一个 token，不增加该批耗时，也不消耗 prefill token 预算。这是明确采用的混批近似，不代表实机混批已标定。请求全部重算和新增 prompt 完成后，最后一块 prefill 产出一次首 token；后续 decode 每步产出每请求一个 token。默认纯 decode 使用 layer-major KV 布局的一组统一参数，按本步所有成员的实际上下文总量计时，并保留多步合并优化。相同总上下文的单步耗时不再因 batch 跨过 3 或 6 而跳变；多步时仍按每步新增 `batch` 个 KV token 增长。`decode_bands` 支持单项统一配置，也保留旧三项配置（batch 1–2、3–5、6+）的读取与计算。

Decode 参数来自 `../experiment-jetson/20261214_jetson_decode_kv_breakdown/results/layer_major_002/`，布局设置为 `KVCACHED_CONTIGUOUS_LAYOUT=false`；归因与墙钟对照见同实验的 `results/layout_analysis_001/summary.md` 和 `wall_without_capture_steps.csv`。原实验的六个标定端点覆盖 batch 2、3、6 各两个上下文形状。每个端点沿用原分析的稳态步位置 16–79，排除采集窗口与首个恢复步（32–38），保留 57 步；`mean_batch_context_tokens` 从对应原始 `waves.jsonl` 的成员上下文求和后取均值。

对六个端点等权拟合 `step_s = intercept + slope × mean_batch_context_tokens`，得到 `intercept = 0.04039926667460919 s`、`slope = 3.7964457795908213e-7 s/token`。设置 `kv_knee_bytes=0`（这些端点不足以独立识别额外拐点），以模型权重字节数除以截距得到 `weight_bytes_per_s=84159943480.7783`，以 KV 字节/token 除以斜率得到 `kv_bytes_per_s=302093080366.2393`。这是整批整步墙钟的有效增量参数，不是物理 DRAM 峰值或每请求带宽，也不是 profiler 中 attention kernel 的独立带宽。

计入整数取整后，六个拟合端点的最大相对误差约 2.2%；这些端点不是独立留出集，`calibration_accepted` 继续为 `false`。新的 calibration ID 区分旧 token-major 分档结果；prefill 的拟合系数沿用 `campaign_003`。

```python
from experiment_config import CONFIG
from sim.timing import Timing

timing = Timing(CONFIG.experiment.profile)
prefill_ns = timing.prefill_ns(((4096, 64), (8192, 128)), finishing=1)
decode_step_ns = timing.decode_span_ns(batch=2, context=4097 + 8193)
approximate = timing.prefill_from_totals(batch=2, new_tokens=192, total_context=12480, finishing=1)
```

Prefill 成员用 `(缓存前缀, 新增 token)` 表示。只知道聚合量时，`prefill_from_totals` 将总量均匀分配给成员并标记形状近似。Decode 的 `context` 包括本步新写入的位置，`steps` 可选，默认 1。吞吐可用批次处理的 token 数除以耗时换算。

原 token-major 三档模型的 2048-token 实机留出回放中，decode 累计时长偏差满足 10% 门槛，prefill 累计时长低估约 12%；该留出结论不适用于新的 layer-major decode 参数。默认运行仍使用函数模型。`config.json` 保存生效参数，`status.json` 和 `report.md` 标记计时标定状态，`runs.csv` 提供各阶段外推批次数和 GPU 时间占比。旧吞吐率时延模型已删除，旧配置需移除吞吐率字段并显式提供 `ResourceTiming`。

重算执行时间统一计入任务的 `prefill_s` 和运行的 `prefill_gpu_s`，`reprefill_tokens` 仍单独记录重算量。混批 GPU 时间全部计入 `prefill_gpu_s`，`decode_gpu_s` 仅统计纯 decode 批次，二者之和为 GPU 服务时间。删除独立的 `reprefill_s`、`reprefill_gpu_s`、重算外推时间及 `gpu_wait_during_reprefill_s`；外推指标只保留 prefill/decode 两类。`mixed_batches` 统计混合批次；`decode_batches` 包含混批中的单步推进；最大 prefill/decode batch 分别统计该类型成员数。

`batch_start` / `batch_finish` 事件用 `batch="mixed"` 表示混批，以同序的 `job_ids`、`member_kinds`、`context_tokens`、`tokens`、`restore_tokens` 和 `new_tokens` 记录成员快照，替代独立重算事件。Prefill 的上下文为已驻留前缀，decode 的上下文包括本步新写入位置。Productive 内存积分按成员统计：纯重算成员排除，处理新增 prompt 或 decode 的成员计入；混批中同时重算并处理新增 prompt 的成员整段计入。

## 接入其他轨迹

仿真读取 Agent Trace v2 数据集。`dataset.json` 声明轨迹与分类的对应关系以及全局顺序。每类目录中的 `class.json` 记录首轮输入的最长共享 token 前缀，下级目录存放单条轨迹的推理、工具和内存证据。当前数据集共 18 条 trace、4 个类别，包括普通 SWE、observation masking SWE 和 Terminal。等比例混合样例使用普通 SWE、Terminal；masking SWE 有独立配置。 [数据契约](trace/FORMAT.md)

已删除 20 条后续轮次 `prefix_tokens` 缺失的旧 trace，并从 `/root/trace/datasets/batch-20261206-162140-openhands-warmup-prefix` 导入 15 条 `token_match` trace（普通 SWE、masking SWE、Terminal 各 5 条），保留原有 3 条 `provider_cache_proxy` SWE trace。全部 515 轮推理均有 `prefix_tokens` 数值；其中 400 轮来自精确 token 匹配数据，115 轮来自缓存命中数代理数据。新导入的三类首轮共享前缀均为 `exact`，保留的旧 SWE 类仍为 `missing_token_ids`。OSWorld 的 5 条旧 trace 已移除，当前不提供 OSWorld 样例配方。

本机 `~/trace` 导出仓库提供 `agent_trace.Recorder`、离线写入 API，以及 `export`、`validate` 和 `convert-openhands` 命令。在 workload 文件中用 `Sources(dataset=Path("/绝对路径/数据集"))` 配置导出的数据集；相对路径以该 workload 文件所在目录为基准。可用 `class_ids` 筛选类别并保留数据集顺序，或用 `trace_ids=("run-b", "run-a")` 明确选择和排序轨迹。两者同时指定时，轨迹必须属于所选类别。仿真输出的 `sources.json` 记录分类和共享前缀。

## 混合 workload 配置与批量实验

[workloads/balanced.py](workloads/balanced.py) 给出普通 SWE 与 Terminal 两类等比例配置。`sources` 定义可选 trace 的全集；`groups` 用名称、权重与筛选条件定义互不重叠的候选池：

```python
from pathlib import Path
from sim.config import Sources, TraceGroup, WorkloadConfig

WORKLOAD = WorkloadConfig(
    name="swe-terminal",
    sources=Sources(dataset=Path("../trace")),
    groups=(
        TraceGroup("swe", 3, match={
            "tool_environment_id": "swe-bench-arm64",
            "agent_harness_id": "openhands-sdk-43376f1-maxiter40",
        }),
        TraceGroup("terminal", 1, match={"tool_environment_id": "terminal-bench-arm64"}),
    ),
    replacement=True,
)
```

每个组还可用 `class_ids`、`trace_ids` 筛选，与 `match` 取交集。`match` 支持 `tool_environment_id`、`agent_harness_id`、`model` 的精确匹配。分组不设置筛选条件时使用整个来源池。候选顺序沿用 `Sources` 的加载顺序；未知 ID、空池和组间 trace 重叠均报错，包括权重为零的组。权重必须有限、非负且至少一项为正。

比例通过最大余数法转为任务数量，同余数按分组配置顺序分配。`balanced` 在并发度 4/6/8 下分别分配 2/2、3/3、4/4；小并发时部分组可能为零。各 seed 使用相同组成，组内均匀随机抽样后再打乱任务顺序。默认放回，适合超出 trace 数量的并发实验；`replacement=False` 时每条 trace 在单个 workload 中最多出现一次，配额超出候选池大小即报错。

采样版本、seed、并发度及分组名称决定随机流，不受 workers、quick/full 或执行顺序影响。不同并发度独立采样，不保证低并发任务是高并发任务的子集。所有策略共用同一份采样结果。

先生成计划检查实际配额及任务清单：

```bash
python -m sim run --config experiment_config.py \
  --workload workloads/balanced.py --out results/balanced-preview --dry-run
```

预览写出 `config.json`、`sources.json`、`traces.json`、`workloads.json`、`plan.json`，`status.json` 为 `planned`，不执行仿真或 Oracle，无需安装 CP-SAT。正式运行使用新的输出目录并去掉 `--dry-run`。`--quick` 仍只保留第一个 seed，不缩减 Oracle 搜索预算。

六份样例为 `swe.py`、`swe_masking.py`、`terminal.py`、`balanced.py`、`swe_heavy.py`、`swe_three_traces.py`。`swe_heavy.py` 使用普通 SWE 与 Terminal 的 3:1 比例；`swe_three_traces.py` 仅选择保留的 3 条代理统计 SWE trace。可以复用系统配置逐份运行：

```bash
batch_dir="results/mixed-$(date +%Y%m%d-%H%M%S)"
for workload in workloads/*.py; do
  name="$(basename "$workload" .py)"
  python -m sim run --config experiment_config.py \
    --workload "$workload" --out "$batch_dir/$name" --quick || exit "$?"
done
```

`sources.json` 保存两份配置文件的 SHA-256、输入文件哈希和候选池；计划保存归一化权重、实际配额、采样版本与逐任务来源。配方指纹由有效采样配置、候选数据和输入哈希计算，不含配方显示名、路径、seed、并发度或系统参数；等比例缩放权重不会改变指纹。跨目录绘图可合并同指纹的多次采样，调用方仍需选用相同的系统配置。

## 数据与内存账本

- 按推理请求 ID 关联工具调用。一轮中重叠的工具区间按时长并集重放。常驻量和峰值分别取有效空闲样本中位数和有效执行样本最大值，也可以提供同一工具环境的实测标定值。迁移后的默认样例保留原批次的采样统计范围。
- 每轮按轨迹中的输入和输出 token 数重放。同一 Agent 的可复用前缀也由轨迹提供，未知值按 0 重放。按配置的推理计时函数推进每批 token。每次准入预留当轮峰值 KV，推理推进时把预留量转为物理驻留。恢复时只重算丢失的可复用前缀，重算进入普通 prefill 队列，可与其他 prefill 和 decode 请求共同推进。
- 工具保留环境常驻量，工作期间占用执行峰值。空闲环境经过保存、写入与释放阶段后才交还 DRAM。恢复预留执行与恢复峰值中的较大值，读盘和恢复可以与其他 agent 的执行重叠。磁盘读写使用同一个 FIFO 通道。历史恢复总时长用于校准，读盘份额是配置代理。
- 固定分区在扣除静态保留后限制每侧额度，两侧各用自己的 FIFO 和本侧 LRU，每侧最多一笔回收。共享池把推理与工具申请放进统一 FIFO，按请求顺序直接准入或启动全局回收；已启动回收的请求不再阻挡下一笔普通请求，多笔回收可以同时进行。最早尚未启动回收的请求若无法凑够容量或自身正在被驱逐，仍阻挡后续普通请求。KV 按剩余缺口向上取整到完整 token，从尾部驱逐并保留连续前缀。工具环境整份释放，每次 KV 驱逐沿用 `kv_evict_s`。
- 每笔回收独立预留空闲空间，只在其驱逐实际完成后补入释放的内存，多余部分回到公共空闲空间；其他请求不能使用这笔预留。回收期间保护请求在申请侧已有的驻留，另一侧仍可回收，同一对象不能被同时驱逐。请求等待自己的全部驱逐完成后即可准入，允许后发先至；自然释放的空间不触发提前准入，也不取消已启动的驱逐。工具保存和释放阶段可重叠，磁盘读写仍使用同一个 FIFO 通道。Belady 和离线 Oracle 共用这一并行回收机制。
- 共享池和宽预算组都允许驻留命中的请求直接准入。所需 KV 前缀完整驻留或工具环境仍在内存时，只要本轮新增用量能放入未预留的额度，请求就可以提前通过。进行中的回收请求不参与驻留命中直通。`head_at_ns` 记录请求首次成为最早尚未启动回收的普通请求的时刻，之前为 FIFO tail wait，之后（含回收过程）为 FIFO head wait；尚未到达该位置便直通或被 Oracle 越序处理的请求可为空，等待时间全部计入 tail wait。两者之和等于内存等待时间。由并行回收正常推进产生的准入不计入驻留命中或 Oracle 越序。实际申请超限和队列无法继续推进分别记账。

## 驱逐策略与全轨迹 Oracle

`sim run` 默认运行无预取的全轨迹 oracle。可以在 `experiment_config.py` 中将 Oracle 配置改为 `oracle=OracleConfig(rollouts=128)`，再运行较小搜索预算的 quick 实验。

```bash
python -m sim run --config experiment_config.py --workload workloads/balanced.py --out results/offline-oracle-quick \
  --quick
```

要计算 CP-SAT 下界，先在项目专用 Python 环境安装 `requirements-oracle.txt`，再将配置改为 `oracle=OracleConfig(bound="cp-sat")`，运行完整矩阵：

```bash
python -m sim run --config experiment_config.py --workload workloads/balanced.py --out results/offline-oracle-full
```

每个 workload 运行两类同预算基线、一个 Belady 策略、一个全轨迹 oracle 和一个宽预算诊断组。

| 策略 | 作用 |
| --- | --- |
| `fixed` | 扫描 `inference_splits` 配置的固定分区比例。每个并发度在各 seed 上汇总后，依次按完成数、goodput 择优，同分取较小的推理份额。 |
| `shared` | 使用同预算共享池，统一 FIFO 启动、并行全局回收、驻留命中直通和全局 LRU。 |
| `belady_oracle` | 沿用 `shared` 的准入和回收机制，将无用 KV 尾部归入 `never`；按 `never > blocked > known` 选择驱逐顺序，`never` 和 `blocked` 组内按 LRU，`known` 按下一次内存申请排序。 |
| `oracle_offline_no_prefetch` | 用完整未来轨迹搜索程序与轮次准入、等待和驱逐决策，支持无用 KV 尾部的部分回收。工具和 KV 恢复由实际请求触发。 |
| `relaxed` | 放开动态 DRAM 容量限制，用于诊断容量的影响。结果见 `runs.csv` 和 `agents.csv`。 |

Belady 把每个 Agent 的 KV 和工具环境作为两个驻留对象。遇到可满足但需要在多个候选对象中选择的回收时，从当前事件、队列、GPU 和磁盘状态复制一份保留真实容量的预测副本，不使用 `relaxed`，也不启动新的驱逐。预测继续推进已准入工作，并允许按原有 FIFO 和驻留命中规则无需驱逐即可满足的申请准入。“返回”指下一次申请提交，而非准入或执行完成。

每个对象的预测结果分为 `known`（提交时间和顺序已知）、`never`（根据剩余轨迹确定不再申请）和 `blocked`（未来申请依赖另一侧解除准入阻塞）。处理完同一时刻的事件和可直接准入的申请后，仍因容量不足、FIFO 等待或驱逐未完成而阻塞的请求停留在准入边界；对应对象本次记为 `blocked`，不等待之后自然释放内存再补算。已经提交且仍在排队的对象自身属于 `known`，但只有满足驻留命中条件且新增用量能放入未预留空间时，才能跳过 FIFO。

每轮推理完成后，以下一轮的有效复用前缀 `int(prefix_tokens * prefix_fraction)` 为边界，将驻留 KV 划分为有效前缀与 never-used 尾部。末轮完成后，等待工具执行期间的整份 KV 都属于 never-used。标记不会提前释放内存，尾部在驱逐完成、下一轮推理准备或任务清理时才实际释放；正在推理的 KV 和预留空间不属于 never-used。此规则适用于所有 workload，包括 `swe_masking`。

Belady 将无用尾部与其他 `never` 对象合并排序，组内统一按 LRU，不额外优先 KV 尾部；有效前缀独立沿用原有的未来申请预测。若 100 token 的 KV 只有前 60 token 会复用，选中其尾部时最多只能以 `never` 优先级回收 40 token，剩余缺口须继续按候选排序选择。一个对象的尾部与前缀均被选中时合并为一次物理驱逐，只收取一次 `kv_evict_s`。fixed/shared 的驱逐决策不读取此分类，仍按原有整对象 LRU 和按缺口部分释放规则运行；relaxed 不新增驱逐。

驱逐依次选择 `never`、`blocked`、预测中提交最晚的 `known`、已经提交但仍在排队的 `known`。`never` 和 `blocked` 组内按 LRU；`known` 的同纳秒申请按提交顺序倒序。每次回收仅生成一次排序，选够空间即停止。KV 从尾部按缺口释放完整 token，工具环境整份释放，实际准入等待内存物理释放。预测不包含本次所选驱逐产生的后续影响，驱逐收益以实际配对回放衡量。

`belady_comparisons.csv` 按同一 workload 和 seed 对比 Belady 与共享池 LRU。双方全量完成时，累计端到端时延差为 `shared − belady_oracle`，正值表示 Belady 更快。如果任一方未完成全部任务，则记录完成数和失败原因，时延差留空。

搜索从所有程序都可按到达时间进入共享请求队列的调度开始，再搜索不同的程序槽位和准入次序。搜索用当前工作集、剩余窗口、下次复用和恢复成本给候选排序，再以完整事件回放优先选择完成数最多、全量完成时累计时延最低的方案。全轨迹 Oracle 保留原有回收候选，并增加跨对象组合无用尾部的候选；恢复成本只计算实际丢失的有效前缀，释放无用尾部的恢复成本为零，但仍收取驱逐耗时。主动驱逐既可释放整份空闲对象，也可只释放 KV 无用尾部。尾部候选不强制优先执行，最终由完整回放选择。调度动作的 `victim_release_bytes` 与 `victims` 一一对应；主动驱逐的 `release_bytes` 为 0 时沿用整对象驱逐，否则使用明确释放量。搜索与回放使用相同释放量。`oracle.rollouts` 默认为每个 workload 最多 512 次完整回放，`execution.workers` 控制并行 workload 数。

累计端到端时延从原始到达开始计时，包含程序槽位排队。设基线实测为 `B`，获选调度实测为 `U`，可证下界为 `L`。已实现的优化是 `B−U`，理论上最多可节省 `B−L`，获选调度距离最优至多为 `U−L`。默认的解析下界使用任务的必做依赖链，并分别对 prefill、decode 必做工作量构造单位容量服务器松弛，取较大的下界；两类工作可能在混批中重叠，不直接相加。Decode 下界同时覆盖纯 decode 与混批单步耗时。可选的 CP-SAT 下界另外保留每轮推理与工具的 DRAM 峰值和依赖关系，向下取整时间并放宽恢复和批次冲突。求解超时继续使用已证明的下界。`oracle.solve_s` 默认为每个 workload 20 秒。 [CP-SAT 文档](https://developers.google.com/optimization/cp/cp_solver)

完整运行汇总 `burst` 的所有并发度和 seed，并按基线分别验收。双方均完成全部任务且累计 `U < B` 时，该基线的对比通过。`comparisons.csv` 每个 workload 有两条基线对比记录，含实际固定分区比例、整数纳秒结果、上下界、完成数、失败原因和利用率。配对双方均全量完成时才计算 `B−U`。`oracle_schedules.json` 与 `events.jsonl.gz` 记录获选动作及其实际回放。`status.json` 的 `by_baseline` 记录各基线的汇总结论。替换实验 config 或 trace 后可直接使用同一命令重新生成到达、候选和下界。

## 结果

| 文件 | 内容 |
| --- | --- |
| `config.json`、`sources.json` | 生效参数、场景配置、契约版本、轨迹来源和输入 SHA-256 |
| `traces.json`、`workloads.json` | 归一化轨迹、内存证据与前缀覆盖信息、各对照组共用的到达清单 |
| `plan.json` | 执行前展开的场景与 workload、策略矩阵、实际进程数和回放预算 |
| `runs.csv`、`agents.csv` | 逐 seed 的运行和 Agent 指标、失败原因、队首和队尾等待、驻留命中直通和 oracle 越序准入 |
| `events.jsonl.gz` | 纳秒粒度的回放事件、内存账本、驱逐和恢复 |
| `oracle_schedules.json` | 每个 workload 的获选 oracle 调度和回放次数 |
| `comparisons.csv` | 全轨迹 oracle 与同预算基线的累计时延、最佳固定分区和最优性差距上界 |
| `belady_comparisons.csv` | 逐 workload 的共享池 LRU 与 Belady 配对结果 |
| `report.md` | 全轨迹 oracle 验收和共享池 Belady 对照 |

Goodput 的分母为首个到达到最后一个任务终态之间的时间。部分失败时结合完成数和成对完成样本一起解读。结果是当前假设下的仿真证据。真实设备的内存占用、批吞吐和恢复开销仍需独立校准。

事件快照中的 `kv_never_used_bytes` 记录仍然物理驻留的无用 KV，`kv_reuse_classified` 事件记录来源轮次、有效前缀和无用尾部。驱逐开始与完成分别记录 `never_used_bytes_to_free` 和 `never_used_released_bytes`。所有策略均输出这些观测值，但只有两种 Oracle 在决策时使用该分类。`runs.csv` 包含 `peak_kv_never_used_bytes`、`kv_never_used_byte_ns`（包含驱逐等待时间的字节·纳秒积分）和 `kv_never_used_evicted_bytes`；`agents.csv` 包含任务级 `kv_never_used_evicted_bytes`。回收量仅统计驱逐实际释放的部分，不包含正常轮次切换丢弃或终止清理；现有内存图保持不变。

`results/v1` 的历史共享池采用两侧分别排队、同侧回收。`results/v2` 对应统一 FIFO、驻留命中准入和全局 LRU。

## 内存利用率可视化

使用项目专用环境和独立的绘图依赖。下面两组用同一份 16 GiB、8 并发、seed 0 的工作负载做对照。
安装专用环境
```bash
python -m pip install -r requirements-viz.txt
```
运行绘制脚本
```bash
conda activate aws-py310
python -m sim plot-memory \
  --run "$sim_run_dir" \
  --case burst/n8/seed0/fixed90 \
  --case burst/n8/seed0/shared \
  --case burst/n8/seed0/oracle_offline_no_prefetch \
  --case burst/n8/seed0/belady_oracle \
  --case burst/n4/seed0/fixed90 \
  --case burst/n4/seed0/shared \
  --case burst/n4/seed0/oracle_offline_no_prefetch \
  --case burst/n4/seed0/belady_oracle \
  --out "${sim_run_dir}-memory"

python -m sim plot-memory \
  --run "results/offline-oracle-quick" \
  --case burst/n8/seed0/fixed90 \
  --case burst/n8/seed0/shared \
  --case burst/n8/seed0/oracle_offline_no_prefetch \
  --out "results/offline-oracle-quick-memory"
```

图中使用仿真分钟和 GiB。**物理驻留**为推理 KV 与工具当前占用的字节数，包含空闲或等待释放的状态。**正在执行**为当前 prefill（含重算）、decode 或混合批次的全部成员驻留 KV，加上执行调用、读取 checkpoint 或恢复中的工具内存。磁盘排队期间，恢复内存只计入物理驻留。两条曲线的差值表示未参与当前执行的驻留量。

每个点按各状态在该分钟内持续的仿真时间计算加权平均，最后不足一分钟按实际时长计算。水平虚线表示总 DRAM 扣除模型和系统静态保留量后的预算。每个面板标题用同一预算作分母，分别给出全程时间加权的平均驻留占用（`mean resident / budget`）和平均执行占用（`mean active / budget`）。

`memory_minute.csv` 保存图中的区间和均值，以及以 0–1 表示的每分钟执行占用与驻留占用之比。`memory_timeline.csv` 保存计算前的事件时点与内存快照。CSV 使用纳秒和字节。

`--case` 可多次指定，case ID 见运行目录的 `runs.csv`。对旧运行（如 `results/v1`）加 `--resident-only` 可生成物理驻留曲线，其执行数据列为空。每次输出到新目录。

## 平均 trace 端到端时延可视化

使用 `requirements-viz.txt` 中的绘图依赖，从已有仿真输出生成 `mean_trace_e2e.png`。

```bash
python -m sim plot-latency --run "$sim_run_dir" --out "${sim_run_dir}-latency"
```

每个场景与 workload 指纹单独生成面板，再按并发度分组，各柱对应一项策略或一个固定分区比例。柱高为 `agents.csv` 中该组已完成 trace 的 `e2e_s` 算术均值，单位为秒，从原始到达开始计时。若有未完成的 trace，图中标注完成数与提交数。没有完成样本的组标为 `N/A`。同一配置的多份采样可以重复传入 `--run`，同场景、配方指纹、并发度和策略下的每次 trace 重放等权计入均值；不同配方不会合并，旧结果进入独立的旧格式分组。

## 请求吞吐量可视化

使用相同绘图依赖，从已有运行生成推理侧 `inference_throughput.png` 和工具侧 `tool_throughput.png` 两张柱状图，无需重新仿真。两张图沿用时延图的尺寸、场景与 workload 指纹分面、并发度分组、策略配色和图例，纵轴为 `Request throughput (steps/s)`。

```bash
python -m sim plot-throughput --run "$sim_run_dir" --out "${sim_run_dir}-throughput"
```

每次运行的推理吞吐量为 `runs.csv` 中的 `rounds_executed / makespan_s`，一次完整推理请求计一个 step。工具吞吐量为 `events.jsonl.gz` 中该 case 的 `tool_finish` 事件数除以同一 `makespan_s`，同一推理轮后的多个工具调用合计一个 step。分母从首个任务到达到最后一个任务终态，包含排队与另一侧执行时间。两侧均统计所有 trace 已完成的步骤，包括最终失败 trace 在失败前完成的步骤；部分失败时标注 trace 完成数/提交数。

`--run` 可重复指定；同场景、workload 指纹、并发度及策略下，每次运行（各 seed、各输入目录）的吞吐量等权取算术均值。不同配方不合并，缺少指纹的历史结果单独分组。零时长运行不参与均值，无有效样本时显示 `N/A`；正时长内完成零步时显示零值。输入必须包含必要 CSV 字段和每个 case 从 `case_start` 到 `drained` 的完整事件日志，否则报错。每次输出到新目录。

## 扩展实现

| 模块 | 职责 |
| --- | --- |
| `sim/config.py` | 配置类型、默认值、兼容加载与校验 |
| `sim/plan.py`、`sim/sampling.py` | 分组解析、最大余数配额、可复现随机采样及 burst 运行计划 |
| `sim/policies.py` | 策略行为、说明、默认矩阵及 `ComparisonSpec` 比较关系 |
| `sim/experiment.py` | 调度 workload 搜索、`execute_case()` 回放和报告汇总 |
| `sim/metrics.py`、`sim/results.py` | 指标计算与结果写入 |
| `sim/engine.py` | 离散事件推进、内存账本和执行动作 |

运行计划直接展开并发度与 seed，不再维护多场景抽象或场景专用配置。新增策略时集中维护 `PolicySpec` 和相应控制逻辑；比较关系由 `ComparisonSpec` 显式指定，只汇总输入中具备所需策略的 workload。

用 `Policy("belady_oracle")` 调用 `Simulator.run()` 即可运行 Belady。全轨迹 Oracle 通过 `search_variant(..., budget=...)` 搜索并回放，也可以用 `search_variant(..., replay=False)` 取得候选后交给 `replay_candidate()`。直接以全轨迹 Oracle 策略调用 `Simulator.run()` 时需要传入 `admission` 控制器。完整实验入口为 `run_experiment(config, config_file, out, quick=False, *, workload, workload_file=None, dry_run=False)`。原来的 `OfflineOptions` 和单独的 `offline=` 参数已由 `RunConfig` 中的 `oracle`、`execution` 替代。

`config.json` 的 `schema_version` 为 6，保存系统配置与独立 `workload`，设备配置只接受资源瓶颈模型。`plan.json` 的 `schema_version` 为 3，新增采样摘要和各并发度的实际配额。CSV 包含 `workload_name`、`workload_fingerprint`，Agent 行包含 `group`、`class_id`。`Experiment` 只保留 `profile`、`concurrency`、`inference_splits` 和 `seeds`。Python 调用方用 `load_workload(path)` 加载配方，或直接构造 `WorkloadConfig`；后者的 dataset 路径由调用方负责解析。`build_plan(config, traces, quick=False, *, workload, provenance=None)` 使用 `load_traces()` 返回的 provenance 解析类别和元数据筛选。

## 一次性运行脚本
```bash
sim_run_dir="results/sim-$(date +%Y%m%d-%H%M%S)"
conda activate aws-py310
python -m sim run --config experiment_config.py --workload workloads/swe_three_traces.py --out "$sim_run_dir" --quick
python -m sim plot-memory \
  --run "$sim_run_dir" \
  --case burst/n8/seed0/fixed90 \
  --case burst/n8/seed0/shared \
  --case burst/n8/seed0/oracle_offline_no_prefetch \
  --case burst/n8/seed0/belady_oracle \
  --case burst/n8/seed0/relaxed \
  --out "${sim_run_dir}-memory"
python -m sim plot-latency --run "$sim_run_dir" --out "${sim_run_dir}-latency"
python -m sim plot-throughput --run "$sim_run_dir" --out "${sim_run_dir}-throughput"
```
