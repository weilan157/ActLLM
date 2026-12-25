# 机械臂/夹爪迁移学习与多轮执行统计（2026-12-25）

目标：把 `stack` 上 `franka+robotiq` 多轮学到的 **LLM 语义记忆** 迁移到其他机械臂/夹爪，并用
逐轮指标回答：学到的经验到底让 **整体速度更快**、**精度更高**、还是 **轨迹更合理**；迁移是否成立。

> 这不是“多训练一个网络”的迁移学习，而是 **LLM 技能迁移**：源任务通过反思把经验写进
> `playbook`（`keep/revise/speed_optimize` + `active_skills` + `speed_goal` + `reason`）和
> `lessons`；目标把语义记忆带过去，由目标 LLM 根据当前机械臂/夹爪图像重新 grounding、
> 决定是否采纳或改写。controller 不评分、不冻结、不替 LLM 选配方。

## 1. 自动化基准与运行方式

新脚本：`benchmarks/transfer_learning_bench.py`。

```powershell
# 完整：源 franka+robotiq 学 3 轮 → 2 个目标各自 scratch vs transfer，各 2 轮
.\.venv\Scripts\python.exe benchmarks\transfer_learning_bench.py `
  --source-rounds 3 --rounds 2 --targets ur10:robotiq franka:ability `
  --tag transfer_pilot_1225

# 用已学语义记忆做干净对照（只迁移 LLM playbook/active_skills，不搬源机坐标/旧规则）
.\.venv\Scripts\python.exe benchmarks\transfer_learning_bench.py `
  --source-memory artifacts\learning_transfer\transfer_pilot_1225\source_memory.json `
  --memory-scope playbook --rounds 2 --targets franka_fr3:robotiq franka:umi `
  --tag transfer_pilot2_playbook_only

# 单格方向兼容性（可选）：先确认没有构建/夹爪异常；UI 正在运行时必须隔离 quadrants cache
$env:QD_OFFLINE_CACHE_FILE_PATH = "artifacts\qdcache_test"
```

协议：

1. **SOURCE**：新 `DemoController`（`stack/franka+robotiq`，seed 0，camera 240，真实 DeepSeek）。
   同一指令连续跑 `--source-rounds` 轮；每轮之间 `reset(seed=0, keep_memory=True)`：场景回初始
   状态，但 LLM 保留 playbook、技能规则、lessons、conversation 和 outcome ledger。
2. **语义迁移**：导出 LLM 自己写的语义记忆：
   - `full`：playbook + `skill_refinements` + `lessons`；
   - `playbook`（干净迁移）：只带 LLM 的 `playbook.active_skills/recipe/speed_goal/reason`；
   - **不迁移**目标坐标/像素、`sim.task_success`、conversation、outcome ledger、源机械臂的 TCP。
   目标规划 prompt 还会收到一条 `transfer` 提示：机械臂/夹爪可能不同，把迁移内容当假设，
   必须重新读当前图像，不能复用旧坐标。
3. **TARGET A/B**：每个 `arm:gripper` 新建 controller：
   - `scratch`：空记忆；`transfer`：只注入上述语义记忆；
   - 同指令跑 `--rounds` 轮，每轮间同样 `keep_memory` reset。
4. 每轮独立评分（不发送给 LLM）：几何 stack success、最终 XY/Z 误差、步骤/重规划/对齐修正/
   仿真时间/墙钟、TCP 轨迹指标、滑脱事件。逐轮落盘 `results.json`，自动生成 `SUMMARY.md`。

## 2. 指标定义

- **速度**：`steps`（技能数）、`replans`、`alignment_corrections`、`simulation_time_s`（机器人
  仿真时间，最公平的“整体执行速度”）、`wall_time_s`（含 DeepSeek 延迟，受 API 波动影响）。
- **精度**：`stack_xy_error_mm` = 最终红块中心与蓝块中心 XY 距离；`stack_z_error_mm` = 红块中心
  相对“蓝块顶面 + 红块半高”的高度偏差；`stack_success` = **XY ≤25mm 且 |Z| ≤18mm**。
  `sim_task_success` 与 VLM `verified_success` 另记，不混入几何判据。
- **轨迹**：每 tick 采 TCP 得 `tcp_path_m`（三维路径长）、`lateral_excess_m`（水平路径 − 首尾
  水平净位移；越高说明横移/绕路/抖动越多）、`direction_reversals`（水平速度方向反转次数）、
  `align_direction_reversals`（相邻对齐修正方向相反次数）、`rms_jerk_mps3`（由采样位置差分的
  运动抖动；越低越平滑）、`slip_events`（滑脱/空夹持告警次数）。
- **迁移增益**：同目标跨轮均值 `transfer − scratch`；负数表示 transfer 更小（速度/误差/抖动
  更优）；成功率 Δ 越大越好。小样本，仅作描述性统计。

## 3. 信号 1：源任务多轮学习有效（franka+robotiq）

`artifacts/learning_transfer/transfer_pilot_1225/`：

| 源轮 | stack成功 | VLM验证 | steps | replans | 对齐修正 | sim(s) | 墙钟(s) | XY误差(mm) | Z误差(mm) | TCP路径(m) | 多余横移(m) | 方向反转 | RMS jerk | 滑脱 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0/1 | False | 7 | 3 | 4 | 14.45 | 72.16 | 66.82 | +51.72 | 1.3227 | 0.5367 | 12 | 11.52 | 0 |
| 2 | 0/1 | False | 8 | 3 | 4 | 19.75 | 114.78 | 73.55 | −50.00 | 1.8960 | 0.7314 | 13 | 13.45 | 29 |
| 3 | **1/1** | True | **2** | **0** | **1** | **11.10** | 59.61 | **2.55** | −0.26 | **0.9861** | **0.2639** | **5** | 11.25 | **2** |

第 3 轮学出了可复用的 playbook（LLM 自己写）：
- `speed_optimize`；recipe：wrist+front 真中心双视角 pick → fresh 蓝块 top-centre place → 最多一次
  对齐修正 → 慢速下降释放；
- `speed_goal`：一 pick 一 place、0 次重规划、尽量 0 次修正（本轮 2 steps / 0 replans / 1 correction / 11.10s）；
- `active_skills` 3 条（pick / place / move），无绝对坐标；同时保留 3 条 lessons（其中前两条是失败教训）。

**源内结论（多轮）**：成功轮相对前期失败轮：steps 7–8→2、replans 3→0、对齐修正 4→1、sim 14.45/19.75→11.10s、
XY 误差 66.8/73.6→2.55mm、TCP 路径 1.32/1.90→0.99m、多余横移 0.54/0.73→0.26m、方向反转 12/13→5。
即 **更快 + 精度更高 + 路径更直接/横移更少**；**RMS jerk 没改善**（11.52/13.45→11.25），
不能把“更平滑”也当成已证实。源轮次不是同因失败，且每轮一次样本，属于描述性学习曲线。

## 4. 信号 2：第一轮迁移（full memory：playbook+rules+lessons）

`artifacts/learning_transfer/transfer_pilot_1225/SUMMARY.md`：

| 目标 | 条件 | n | stack成功 | 平均steps | 平均replans | 平均对齐修正 | 平均sim(s) | 墙钟(s) | 平均XY误差(mm) | 平均多余横移(m) | 平均方向反转 | 平均RMS jerk | 平均滑脱 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ur10:robotiq | scratch | 2 | 0/2 | 2.0 | 0.0 | 0.0 | 9.10 | 46.8 | 57.72 | 0.1799 | 8.0 | 18.15 | 2.0 |
| ur10:robotiq | transfer | 2 | 0/2 | 2.0 | 0.0 | 0.0 | 9.57 | 41.05 | **52.49** | 0.1851 | 8.5 | 17.85 | 5.5 |
| franka:ability | scratch | 2 | 0/2 | 4.0 | 2.0 | 0.0 | 11.70 | 47.5 | 191.5 | 0.3181 | 7.5 | 10.59 | 4.0 |
| franka:ability | transfer | 2 | 0/2 | 1.0 | 1.0 | 0.0 | 4.30 | 24.11 | 500.7 | 0.1342 | 4.5 | 13.73 | 0.0 |

- **没有迁移成功**：两个目标 scratch/transfer 都是 0/2；**UR10** transfer 的 XY 误差略好
  （57.7→52.5mm）、RMS jerk 略低，但更慢（9.10→9.58s）且滑脱更多（2.0→5.5），远不够成功；
  **franka+ability** transfer 更差（XY 191.5→500.7mm；步数更少是因为早失败、轨迹短/反转少，
  不代表更好）。full memory 里含源机特有的像素/偏移规则，零样本套到不同构型会误导。
- **重要干扰：VLM 假阳性**。UR10 的 4 次运行 VLM `verified_success` 都是 True 并据此写了
  `speed_optimize` playbook，但独立几何判据 XY 误差 51–58mm、红块并未叠上；因此 UR10 的
  “成功轮 playbook”本身不可信。能力手也出现早停/空抓。说明只靠 VLM 自评会污染迁移；
  自动测试必须用独立几何精度，而不能把 VLM “一致”当成功。
- 结论：**full memory 零样本迁移未成立**；“学到的语义”与“照搬源机规则”被混在一起；
  下一轮用 LLM 自己写的 playbook-only（active_skills）在更接近的构型上做干净对照。

## 5. 信号 3：干净语义迁移（playbook-only；更接近的臂 + 1-DOF 夹爪）

`artifacts/learning_transfer/transfer_pilot2_playbook_only/`：只迁移 LLM 的
`playbook`（含 `active_skills`），**不迁移**源机 `skill_refinements`/lessons/坐标。
`franka_fr3:robotiq` = 亲近机械臂（同厂不同型号、同 1-DOF 夹爪）；
`franka:umi` = 同 franka 臂、换 1-DOF UMI 夹爪。

| 目标 | 条件 | n | stack成功 | 平均steps | 平均replans | 平均对齐修正 | 平均sim(s) | 平均墙钟(s) | 平均XY误差(mm) | 平均TCP路径(m) | 平均多余横移(m) | 平均方向反转 | 平均RMS jerk | 平均滑脱 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| franka_fr3:robotiq | scratch | 2 | 0/2 | 6.5 | 2.5 | 0.0 | 25.50 | 95.69 | 418.29 | 6.85 | 4.57 | 19.0 | 75.20 | 3.0 |
| franka_fr3:robotiq | transfer | 2 | 0/2 | 5.5 | 3.0 | 0.5 | 26.62 | 92.75 | **179.50** | 9.53 | 5.84 | 24.0 | 83.22 | 14.0 |
| franka:umi | scratch | 2 | 0/2 | 9.0 | 3.5 | 0.0 | 51.03 | 176.00 | 186.21 | 23.05 | 16.43 | 57.0 | 76.53 | 4.0 |
| franka:umi | transfer | 0 valid† | - | - | - | - | - | - | - | - | - | - | - | - |

† `franka:umi` 的 transfer 两次均遭遇 `GLError`（一次 1 步后异常、一次建场/执行异常，`verified=None`），
不是可比较的算法结果；已排除出结论。其 scratch 两轮有效（0/2 成功，且路径 23m、多余横移 16.4m、
方向反转 57、sim 51s 很夸张），说明 1-DOF UMI 夹爪的 stack 本身还未学会；不能把 GL 失败当迁移结论。

**干净语义迁移结论**：

- `franka_fr3:robotiq`：transfer 的 **最终 XY 误差明显改善**（418.3→179.5mm），但仍是 0/2 成功；
  没有更快（sim 25.50→26.62s，steps 6.5→5.5 但 replans 2.5→3.0、对齐修正 0→0.5），
  轨迹更差（TCP 路径 6.85→9.53m，多余横移 4.57→5.84m，方向反转 19→24，RMS jerk 75.2→83.2），
  滑脱事件 3→14 明显增加。即 **精度方向有一点信号，但速度/轨迹/可靠性没有迁移成功**。
- 即使只带 LLM 自己的 playbook/active_skills，未经过目标上的 adaptation 轮次，仍不能零样本
  跑通另一个臂；`franka:ability`（pilot1）更差，`franka:umi` 尚未学会。当前结论是
  **源内学习有效，跨构型零样本迁移尚未成立**；不能把“XY 误差下降”说成任务迁移成功。

## 5.1 三类指标总回答

| 维度 | 源任务多轮学习（franka+robotiq） | 跨构型零样本迁移 |
|---|---|---|
| **整体速度** | **更快**：steps 7–8→2、replans 3→0、对齐修正 4→1、sim 14.45/19.75→11.10s | **没有更快**：UR10 sim 9.10→9.57s；fr3 25.50→26.62s；ability 11.70→4.30s 是早失败造成的假“更快” |
| **精度** | **更高**：XY 误差 66.8/73.6→2.55mm；第 3 轮实际叠上（z 误差 −0.26mm） | **未到成功**：UR10 XY 57.7→52.5mm；fr3 418.3→179.5mm（改善但 0/2 成功）；ability 191.5→500.7mm 更差 |
| **轨迹合理性** | 成功轮 TCP 路径 1.32/1.90→0.99m、多余横移 0.54/0.73→0.26m、方向反转 12/13→5；**jerk 未改善**（11.52/13.45→11.25） | **没有更合理**：fr3 路径/横移/反转/jerk 全部变差；UR10 横移/反转略差、滑脱 2→5.5；ability 早失败路径短不算更优 |

**答案**：源任务内，学到的经验确实让 **整体更快 + 精度更高 + 路径更直接/少反转**；但“更平滑”未被 jerk 证实。
目前把这份语义记忆零样本迁移到其他机械臂/夹爪，**既没有更快，也没有达到更高任务成功率，轨迹反而更差**。
一个明确的经验是：迁移后精度会率先出现改善信号（UR10/fr3 的 XY 误差下降），但还没有跨过 25mm 成功门限；
需要目标上的 adaptation 轮次与更可靠的视觉验证。

**VLM 假阳性（重要）**：pilot1 的 UR10 4 次运行全部 `verified_success=True`（并据此产出 speed_optimize
playbook），但几何 XY 误差 51–58mm、红块根本没叠上；说明仅凭 VLM 自评会把“看起来像”当成功。
本基准的成功判定因此独立用红/蓝块的几何位置；LLM 只收到真实图像与自己的反思。

## 6. 局限与下一步

- 每格只有 2 轮、1 个 seed，目标 n 小；这是 pilot，不是显著性结论。
- 源 `stack` 成功判据是“红块在蓝块上”几何条件；与 env 自带 `sim_task_success` 并存但分开记录。
- VLM 最终校验对 UR10 出现 4/4 假阳性；后续必须在自动评测里用独立几何指标（本轮已用），
  并研究让 VLM 复核“是否真的叠上”的 prompt/多视角证据；不能把 `verified_success` 当迁移成功。
- 跨构型零样本语义迁移目前未成立；可能需要目标上的 adaptation 轮次（在本机 2 轮内不够）、
  或更明确的 embodiment 条件——由 LLM 在看到目标图像后自行重写 active_skills。
- `ability` 多指手和 `umi` 1-DOF 的夹持物理不同；`umi` 是对照（同 franka、不同 1-DOF 夹爪）。

## 7. 验证与日志

- `tests/test_transfer_learning_metrics.py`：3 项纯指标单测（堆叠成功/XY-Z 误差；TCP 路径/多余横移/
  方向反转/jerk；arm:gripper 解析）。
- `tests/test_retry_runner.py` 6 项含语义记忆 `export_memory()/import_memory()`（只含 playbook/
  rules/lessons，不含坐标/target/conversation/outcome）。
- 全量收集 **413 项**：**412 passed / 1 个 OpenGL 清理 flake**（该测试单独重跑通过），覆盖率
  **80.19%**（12966 statements）；日志 `artifacts/logs/pytest-transfer-final.log`。
- 本次实际运行结果：`artifacts/learning_transfer/transfer_pilot_1225/SUMMARY.md`、
  `artifacts/learning_transfer/transfer_pilot2_playbook_only/SUMMARY.md` 及对应 `results.json`
  （含每轮 TCP trace、事件、playbook、metrics）。
- 运行环境：桌面 UI 正在运行时 quadrants 默认缓存被占用，基准需设
  `QD_OFFLINE_CACHE_FILE_PATH=artifacts/qdcache_test`（仅测试/实验用途）。
