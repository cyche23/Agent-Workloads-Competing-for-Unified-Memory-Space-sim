# 统一内存 Agent workload 仿真

用 Agent 多轮轨迹重放单台统一内存设备上的本地推理与工具执行。比较固定分区、同预算共享池、两个同预算 oracle 和宽预算诊断组，衡量内存排队、KV 重算、工具恢复与端到端表现。

## 运行

需要 Python 3.10 或更新版本。仿真使用标准库，可在普通主机运行。参数入口为 [experiment_config.py](experiment_config.py)，默认加载配置文件旁的 [trace/](trace/)。
运行单元测试
```bash
python3 -m unittest discover -s tests -v
```
运行仿真
```bash
sim_run_dir="results/sim-$(date +%Y%m%d-%H%M%S)"
python -m sim run --config experiment_config.py --out "$sim_run_dir" --quick
```

每次运行指定一个新目录。加上 `--quick` 时，使用第一个 seed 运行 `concurrency` 中所有并发度的 `burst` 场景，跳过 `staggered` 和敏感性分析。每进入一个场景会打印进度，`status.json` 记录执行状态。

## 接入其他轨迹

仿真读取 Agent Trace v2 数据集。`dataset.json` 声明轨迹与分类的对应关系以及全局顺序。每类目录中的 `class.json` 记录首轮输入的最长共享 token 前缀，下级目录存放单条轨迹的推理、工具和内存证据。默认样例来自 DeepSeek / OpenHands 的 `20261013_memory_heavy_resource_maxiter40` 批次，包含 Xarray、scikit-learn 和 Astropy。其前缀状态为 `missing_token_ids`。 [数据契约](trace/FORMAT.md)

本机 `~/trace` 导出仓库提供 `agent_trace.Recorder`、离线写入 API，以及 `export`、`validate` 和 `convert-openhands` 命令。用 `Sources(dataset=Path("/绝对路径/数据集"))` 配置导出的数据集。可用 `class_ids` 筛选类别并保留数据集顺序，或用 `trace_ids=("run-b", "run-a")` 明确选择和排序轨迹。两者同时指定时，轨迹必须属于所选类别。仿真输出的 `sources.json` 记录分类和共享前缀。

## 数据与内存账本

- 按推理请求 ID 关联工具调用。一轮中重叠的工具区间按时长并集重放。常驻量和峰值分别取有效空闲样本中位数和有效执行样本最大值，也可以提供同一工具环境的实测标定值。迁移后的默认样例保留原批次的采样统计范围。
- 每轮按轨迹中的输入和输出 token 数重放。同一 Agent 的可复用前缀也由轨迹提供，未知值按 0 重放。新 token 按配置中的 prefill 和 decode 批吞吐处理。每次准入预留当轮峰值 KV，推理推进时把预留量转为物理驻留。恢复时只重算丢失的可复用前缀，恢复在批边界独占 GPU。
- 工具保留环境常驻量，工作期间占用执行峰值。空闲环境经过保存、写入与释放阶段后才交还 DRAM。恢复预留执行与恢复峰值中的较大值，读盘和恢复可以与其他 agent 的执行重叠。磁盘读写使用同一个 FIFO 通道。历史恢复总时长用于校准，读盘份额是配置代理。
- 固定分区在扣除静态保留后限制每侧额度，两侧各用自己的 FIFO 和本侧 LRU。共享池把推理与工具申请放进统一 FIFO。队首容量不足时，全局 LRU 可以驱逐任意空闲 KV 或工具环境，实际释放后再准入。宽预算组使用相同的准入次序。
- 共享池和宽预算组都允许驻留命中的请求直接准入。所需 KV 前缀或工具环境仍在内存时，只要本轮新增用量能放入未预留的额度，请求就可以提前通过。冷请求、需要恢复的请求和无法直接容纳的请求按 FIFO 等待。实际申请超限和队列无法继续推进分别记账。

## 同预算 Oracle

- `oracle_fifo` 沿用共享池的 FIFO 和驻留命中直通，在队首遇到内存阻塞时比较等待自然释放与跨侧驱逐。`oracle` 同时比较让其他已提交请求先准入的收益，包括冷请求和需要恢复的请求。参与重排的候选取 FIFO 前八个，以及共享池本来会直通的请求。
- 每个回收候选从两侧空闲状态里选出足以覆盖缺口的一组。选取顺序分别使用 LRU、预计释放时间、单位释放字节的释放与恢复代价。队尾请求发起回收时，释放的额度保留给该请求，直到事务完成。
- 每种动作从当前状态独立预演一次，随后按共享池规则继续。窗口默认 30 秒，可在实验配置中设置 `oracle_window_s`。预演可读取窗口内的未来到达和轨迹，遵守 DRAM、GPU 和磁盘账本。评分先比较预测失败数，再比较累计未完成时间加剩余服务时间估计。后者包括窗口末的 KV 重算和工具恢复负担。每次只执行代价最低的动作，同分优先选择共享池的动作。
- `shared → oracle_fifo` 衡量等待与驱逐的收益，`oracle_fifo → oracle` 衡量加入准入调度的净收益。结果给出当前模型下已实现的同预算改善幅度，全局最优改善幅度仍未知。宽预算组提供容量放宽后的诊断参考。

## 全轨迹 Oracle 与优化上界

在项目专用 Python 环境安装 `requirements-oracle.txt` 后运行以下命令。使用 `--oracle-bound analytic` 可用标准库单独运行解析下界。

```bash
python -m sim run --config experiment_config.py --out results/offline-oracle-quick \
  --offline-oracle --quick --oracle-rollouts 128
python -m sim run --config experiment_config.py --out results/offline-oracle-full \
  --offline-oracle
```

同一 workload 运行三个对照组。

| 策略 | 作用 |
| --- | --- |
| `program_fifo3` | 复现 `program-admission-backup` 的三个程序槽位、共享池 FIFO、驻留命中直通和整块 KV 驱逐。 |
| `oracle_offline_no_prefetch` | 用完整未来轨迹搜索程序与轮次准入、等待和驱逐决策。 |
| `oracle_offline` | 加入工具 checkpoint 预取和 KV 前缀提前重算，并将无预取组的获选调度作为候选。 |

搜索用当前工作集、剩余窗口、下次复用和恢复成本给候选排序，再以完整事件回放选择时延最低的可行方案。工具预取走现有 FIFO 磁盘，计入恢复峰值并在恢复后只保留工具常驻量。KV 预取用空闲 GPU 重算下一轮可复用的前缀，计入预留和重算时间。需求批次仍使用既有 GPU 调度，工具执行和新 token 计算按 trace 顺序推进。`--oracle-rollouts` 默认为每个变体、每个 workload 512 次完整回放，`--oracle-workers` 控制并行 workload 数。

累计端到端时延从原始到达开始计时，包含程序槽位排队。设基线实测为 `B`，获选调度实测为 `U`，可证下界为 `L`。已实现的优化是 `B−U`，理论上最多可节省 `B−L`，获选调度距离最优至多为 `U−L`。解析下界使用任务的必做依赖链及单 GPU 必做工作量。默认的 CP-SAT 下界另外保留每轮推理与工具的 DRAM 峰值和依赖关系，向下取整时间并放宽恢复和批次冲突。求解超时继续使用已证明的下界。`--oracle-solve-s` 默认为每个 workload 20 秒。 [CP-SAT 文档](https://developers.google.com/optimization/cp/cp_solver)

完整运行对 `burst`、`staggered` 中所有并发大于 3 的 workload 进行汇总验收。两组需要完成全部任务，且 `U < B`。`comparisons.csv` 给出逐 workload 的整数纳秒结果、上下界、成功数、失败原因和利用率。`oracle_schedules.json` 与 `events.jsonl.gz` 记录获选动作及其实际回放，`status.json` 保存验收结论。替换实验 config 或 trace 后可直接使用同一命令重新生成到达、候选和下界。

## 结果

| 文件 | 内容 |
| --- | --- |
| `config.json`、`sources.json` | 生效参数、场景配置、契约版本、轨迹来源和输入 SHA-256 |
| `traces.json`、`workloads.json` | 归一化轨迹、内存证据与前缀覆盖信息、各对照组共用的到达清单 |
| `runs.csv`、`agents.csv` | 逐 seed 的运行和 Agent 指标、失败原因、队首和队尾等待、驻留命中直通和 oracle 越序准入 |
| `events.jsonl.gz` | 纳秒粒度的事件、内存账本、跨侧驱逐，以及 oracle 候选、预测代价和最终选择 |
| `comparisons.csv`、`report.md` | 最佳固定分区、累计配对延迟节省、尾延迟、吞吐和开销归因 |

Goodput 的分母为首个到达到最后一个任务终态之间的时间。部分失败时结合完成数和成对完成样本一起解读。结果是当前假设下的仿真证据。真实设备的内存占用、批吞吐和恢复开销仍需独立校准。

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
  --out "${sim_run_dir}-memory"

python -m sim plot-memory \
  --run "results/offline-oracle-quick" \
  --case burst/n8/seed0/fixed90 \
  --case burst/n8/seed0/shared \
  --case burst/n8/seed0/relaxed \
  --case burst/n6/seed0/fixed90 \
  --case burst/n6/seed0/shared \
  --case burst/n6/seed0/relaxed \
  --case burst/n3/seed0/fixed90 \
  --case burst/n3/seed0/shared \
  --case burst/n3/seed0/relaxed \
  --out "results/offline-oracle-quick-memory"

python -m sim plot-memory \
  --run "results/offline-oracle-quick" \
  --case burst/n8/seed0/program_fifo3 \
  --case burst/n8/seed0/oracle_offline_no_prefetch \
  --case burst/n8/seed0/oracle_offline \
  --case burst/n6/seed0/program_fifo3 \
  --case burst/n6/seed0/oracle_offline_no_prefetch \
  --case burst/n6/seed0/oracle_offline \
  --case burst/n3/seed0/program_fifo3 \
  --case burst/n3/seed0/oracle_offline_no_prefetch \
  --case burst/n3/seed0/oracle_offline \
  --out "results/offline-oracle-quick-memory"
```

图中使用仿真分钟和 GiB。**物理驻留**为推理 KV 与工具当前占用的字节数，包含空闲或等待释放的状态。**正在执行**为当前 prefill、decode、reprefill 批次的驻留 KV，加上执行调用、读取 checkpoint 或恢复中的工具内存。磁盘排队期间，恢复内存只计入物理驻留。两条曲线的差值表示未参与当前执行的驻留量。

每个点按各状态在该分钟内持续的仿真时间计算加权平均，最后不足一分钟按实际时长计算。水平虚线表示总 DRAM 扣除模型和系统静态保留量后的预算。每个面板标题用同一预算作分母，分别给出全程时间加权的平均驻留占用（`mean resident / budget`）和平均执行占用（`mean active / budget`）。

`memory_minute.csv` 保存图中的区间和均值，以及以 0–1 表示的每分钟执行占用与驻留占用之比。`memory_timeline.csv` 保存计算前的事件时点与内存快照。CSV 使用纳秒和字节。

`--case` 可多次指定，case ID 见运行目录的 `runs.csv`。对旧运行（如 `results/v1`）加 `--resident-only` 可生成物理驻留曲线，其执行数据列为空。每次输出到新目录。
