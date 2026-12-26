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

## 5.2 改进与重测：公共可迁移技能 `common_skills` + 更严格堆叠校验

第一轮迁移失败后，按“尽可能提炼公共知识点作为 skill 方便迁移”做了三项改进：

1. **反思新增 `common_skills`**（1–4 条 LLM 自写的可迁移知识点）：必须有 `trigger/check/action/why_general`，
   要求写成与机械臂/夹爪无关的视觉/本体感受条件；**禁止绝对像素、绝对 TCP 值、源机专用偏移和
   夹爪 DOF 假设**。controller 保存在 `common_skills`，在规划/反思 prompt 中以
   `PORTABLE COMMON SKILL LIBRARY` 呈现，可跨轮合并/修改；`export_memory()/import_memory()` 包含它。
2. **迁移范围 `--memory-scope common`**（默认）：只传 LLM 的 `playbook + common_skills`；源机原始
   `skill_refinements`/lessons/坐标全部不带。`playbook` 模式不带 common，`full` 保留旧的全量方式。
3. **更严格堆叠校验 prompt**：明确“上层方块必须真实落在下层方块顶面，且水平居中在约半个方块宽内；
   并排/桌上/仍夹持/悬空都不算成功；不得根据前一步成功标签或夹爪闭合值推断成功”，并要求至少两视角
   确认；同时在目标测试中加入 `--external-failure-signal`（见 §5.3）。

重测命令：`--source-rounds 3 --rounds 2 --targets ur10:robotiq franka_fr3:robotiq --memory-scope common --tag transfer_pilot3_common_skills`。

**源任务重测（common_skills 版本）**：

| 源轮 | 成功 | steps | replans | 对齐修正 | sim(s) | XY误差(mm) | 通用技能数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1/1** | 6 | 3 | 7 | 20.20 | 15.16 | 3 |
| 2 | **1/1** | 2 | 0 | 1 | 10.85 | 5.64 | 3 |
| 3 | **1/1** | 2 | 0 | 1 | 10.70 | 5.15 | 3 |

重测源三轮 **3/3 成功**（旧 1/3），且第 2 轮就收敛到 2 steps / 0 replans / 1 correction /
10.85s；公开技能 3 条（LLM 自己写的）：

- **pick**：在近景画面点物体视觉中心并配合第二视角，闭合/抬升；若 closedness≈1.0 说明空夹，
  重新张开、重读当前中心再抓；为什么通用：夹持成功用“中段 closedness + 两指间图像确认”。
- **place**：测量到剩余 XY 偏移后，**一次按完整偏移相对移动**再重发 place，不要反复做亚厘米修正；
  为什么通用：避免任何臂/夹爪上的对齐振荡。
- **move**：一次性按已测偏移移动，而不是连续小修正；为什么通用：减少修正预算耗尽。

**目标重测（playbook + common_skills，无源机坐标/规则）**：

| 目标 | 条件 | n | 成功 | 平均steps | 平均replans | 对齐修正 | sim(s) | XY误差(mm) | TCP路径(m) | 多余横移(m) | 反转 | RMS jerk | 滑脱 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ur10:robotiq | scratch | 2 | 0/2 | 2.0 | 0.0 | 0.0 | 9.60 | 54.71 | 0.94 | 0.19 | 8.5 | 17.80 | 2.0 |
| ur10:robotiq | transfer | 2* | 0/2 | - | - | - | - | 170.5 | - | - | - | - | 0 |
| franka_fr3:robotiq | scratch | 2 | 0/2 | 4.0 | 2.0 | 4.0 | 23.65 | 708.79 | 6.24 | 3.09 | 20.0 | 64.35 | 6.0 |
| franka_fr3:robotiq | transfer | 2 | 0/2 | 5.5 | 3.0 | 3.0 | 32.05 | **351.22** | 13.54 | 10.35 | 21.5 | 88.88 | 6.0 |

*UR10 transfer 两次在规划阶段即失败：`two-view pixels disagree`（未执行动作），因此没有轨迹/时间可比性，
不当作有效迁移尝试。*

- 源任务：公共技能提示与更严格校验让**源内学习更快、更稳**（3/3，round2 即 2 steps/1 correction），
  说明“提炼公共知识”对**学习本身**有效。
- 迁移仍 **0 成功**：UR10 的 VLM 仍两次误报 `verified=True`（XY 50–59mm），transfer 又因规划
  `two-view pixels disagree` 无法执行；fr3 transfer 的 XY 误差 708.8→351.2mm 有改善，但 sim
  23.65→32.05s、TCP 路径 6.24→13.54m、多余横移 3.09→10.35m、反转 20→21.5、jerk 64.35→88.88、
  滑脱 6→6，**速度/轨迹/可靠性没有改善，也没有成功**。
- 结论：**公共知识点是必要条件，不是零样本充分的**；目标机械臂/夹爪仍需要 adaptation 轮次与
  更可靠的“是否真的叠上”的视觉判定。

## 5.3 外部二元失败反馈：修掉 VLM 假阳性对学习的污染

UR10 上“VLM `verified=True` 但几何 XY 误差 50–58mm”会让 LLM 误以为成功并写入
`speed_optimize`，污染后续 playbook。测试基准增加 `--external-failure-signal`（默认开）：
当且仅当独立几何判据判失败、VLM 却报成功时，给 LLM 一条**二元 “NOT ACHIEVED”** 信号，触发
`reflect_external_failure()` 的失败反思——**不传任何坐标/目标/仿真状态**；这与 `retry_runner`
的外部二元信号相同，相当于“人/独立验收说没做成”。这是评测反馈，不是 controller 替 LLM 选配方。

UR10 重测（`artifacts/learning_transfer/transfer_pilot4_external_signal/`）：

- scratch round1：VLM 仍误报成功（XY 50.89mm）→ 外部信号触发失败反思，playbook 从
  `speed_optimize` 改为 `revise`；round2 的 VLM 判定变为 `False`（不再假阳性），但 7 steps/
  3 replans/5 corrections、XY 67.9mm、滑脱16，仍失败。
- transfer：不再在规划阶段直接失败（两轮都执行了）：round1 5 steps/2 replans/3 corrections/
  14.35s/XY 53.4mm/滑脱7；round2 8 steps/3 replans/0 corrections/15.75s/XY 201.8mm/滑脱6；
  仍 0/2 成功。外部二元信号修正了“假成功学习”，但并不能让公共技能跨构型直接成功。

## 5.4 目标为什么还不行 → 抽象迁移层 `abstract_principles`（2026-12-26 重测）

### 5.4.1 从目标日志定位的具体失败原因

对 `transfer_pilot3_common_skills` / `pilot4` 逐轮检查发现，目标失败集中在：

| 患者（根因） | 日志证据 |
|---|---|
| 新臂的视觉 grounding 不建立 | UR10 transfer 连续 2 次 `two-view pixels disagree: max reprojection error 23.86/24.74px > 20px`；pilot4 中 overhead 指到绿块、wrist pixel2 是空桌面、单视角偏差 ~4cm |
| 源机 `playbook` 仍在污染 | `--memory-scope common` 还带了源 playbook 的 `wrist+front` 配方/速度目标；UR10 照搬源相机对导致规划校验失败 |
| 夹爪经验写成数值 | `common_skills` 仍出现 “closedness 0.5–0.65” 一类源夹爪阈值；多指/不同夹爪不能直接套 |
| 修正/滑脱恢复不够抽象 | fr3 多次把方块夹到 0.57–0.64 的弱抓取，随后连续对齐 nudge 使 closedness 升到 1.0 滑脱；没有先验证抓持稳健性/换策略 |
| 假成功污染 | 外部件几何判失败但 VLM `verified=True`，LLM 仍写 `speed_optimize`；pilot4 的二元 `NOT ACHIEVED` 反馈能把它改回 `revise` |

### 5.4.2 改进：更抽象的任务原则，且不迁移源 playbook

- 反思新增 **`abstract_principles`（4–6 条）**，任务级、跨 embodiment，明确要求覆盖：
  1. 到新臂/新相机后**重新建立 grounding**：选两个都清楚看到同一物体的视角，检查双视角 reprojection
     一致性；不一致就换视角对或单视角兜底，不要强行套源相机对；
  2. 按**当前夹爪自身基线** + 图像确认来验证抓取，不用源夹爪 closedness 数值；
  3. 稳健放置：足够高的 hover、fresh 目标中心、决定性的少量修正、视觉确认支撑后才释放；
  4. 失败恢复：miss/slip 后从当前图像重新定位，不复用旧像素；修正不收敛就换策略；
  5. 提速：少步骤、不重复 grasp/place。
- `common_skills` prompt 也禁止写具体 closedness 数值，改为相对当前夹爪基线的表达。
- 新迁移范围 **`--memory-scope abstract`（默认）**：只传 `abstract_principles + common_skills`；
  **源 `playbook` 不再迁移**（它是源臂/源相机/源速度目标的配方）。
- 目标 adaptation 轮次从 2 提到 **3**，给新 embodiment 重新 grounding 的机会。
- 仍使用外部二元失败反馈（§5.3）修 VLM 假阳性。

### 5.4.3 重测结果

`artifacts/learning_transfer/transfer_pilot5_abstract_principles/`，`--memory-scope abstract`，
目标各 3 轮：`ur10:robotiq` 与 `franka_fr3:robotiq`。

**源任务（abstract_principles 版本，3 轮）**：

| 源轮 | 成功 | steps | replans | 对齐修正 | sim(s) | XY(mm) | Z(mm) | 公共技能 | 抽象原则 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0/1 | 7 | 3 | 1 | 9.95 | 6.55 | +45.23 | 4 | 5 |
| 2 | **1/1** | 2 | 0 | 0 | 9.40 | 17.01 | −0.58 | 4 | 6 |
| 3 | **1/1** | 2 | 0 | 0 | 9.60 | 17.32 | −0.58 | 4 | 6 |

源第 1 轮 XY 很近但 z 偏 +45mm（红块没有真正叠上，verify=False），第 2/3 轮收敛为
**2 steps / 0 replans / 0 corrections / 9.4–9.6s / XY 17mm** 成功；共导出 6 条抽象原则、4 条公共技能。
LLM 写出的抽象原则包括：到新臂先重新 grounding/选同时可见的视角；按当前夹爪自身基线 + 图像验证抓取；
stack 要 hover 足够高、fresh 目标中心、确认支撑才释放；miss/slip 后从当前图像重定位、修正不收敛就换策略；
计划要短；以及一条源任务经验“视觉对齐清楚时可信任单视角、不因三角化警告重抓”。

**目标重测（abstract_principles + common_skills，无源 playbook）**：

| 目标 | 条件 | n | stack成功 | 平均steps | 平均replans | 对齐修正 | sim(s) | XY误差(mm) | TCP路径(m) | 多余横移(m) | 反转 | RMS jerk | 滑脱 | 规划错误 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ur10:robotiq | scratch | 3 | 0/3 | 3.33 | 1.67 | 2.33 | 13.33 | 132.32 | 0.97 | 0.20 | 10.0 | 11.91 | 1.33 | 0 |
| ur10:robotiq | transfer | 3 | 0/3 | 5.67 | 2.00 | 2.00 | 14.52 | **88.01** | 1.38 | 0.45 | 15.3 | 15.89 | 13.33 | **0** |
| franka_fr3:robotiq | scratch | 3 | 0/3 | 4.00 | 1.67 | 1.67 | 21.17 | 453.22 | 6.65 | 4.37 | 18.0 | 77.63 | 6.67 | 0 |
| franka_fr3:robotiq | transfer | 3 | 0/3 | 3.00 | 2.00 | 0.00 | 17.08 | 423.41 | 9.06 | 6.03 | 17.5 | 85.56 | 2.67 | **1** |

读法与归因：

- **UR10：抽象层带来了“能执行 + 精度信号”**。上轮 `common` 的 UR10 transfer 两次都死在
  `two-view pixels disagree`（未执行）；本轮 `abstract` 的 transfer **3 轮都能执行**，
  XY 均值 132.3→88.0mm（−33%），第 1 轮仅 2 steps/XY 51.0mm（VLM 又假阳性，被外部
  二元信号改成 `revise`）。但第 2/3 轮在 interlock veto 后连续横向 nudge：8/7 steps、xy
  106mm、滑脱 13.3 均值，仍 **0/3 成功**，且 steps/sim/轨迹/滑脱都比 scratch 差。
- **fr3：仍然卡在感知/抓取**。transfer 第 1 轮就 55px 双视角不一致；后两轮 0 个 pick 确认，
  方块被碰出视野/旧像素点击；scratch 也 0/3（XY 132/612/616mm）。transfer 的 XY 均值
  423.4 vs 453.2mm 基本同档，路径/多余横移/jerk 更差，**0/3 成功**。
- **源任务**：2/3 成功，仍能在第 2 轮收敛到 2 steps/0 corrections；但比上一版 3/3 少一轮成功。
  说明“更抽象”没有改善源内成功率，主要价值在跨构型的可执行性/精度信号。

### 5.4.4 为什么目标迁移还不行（这轮证据的结论）

1. **目标分不清“源抽象”与“目标事实”**：抽象原则说“到新臂先重新 grounding、选能同时看见的视角”，
   但 LLM 不知道目标相机对的真实可见性/遮挡；UR10/fr3 都出现 wrist 视图没有红块、overhead 被
   机械臂遮挡、双视角 20–55px 不一致。这个信息只能靠**目标上的测量/试抓**获得，文本抽象补不出来。
2. **抓取物理/夹爪校准是目标专属的**：fr3 多次闭合在空气/浅抓，UR10 veto 后 nudge 时滑脱；
   源任务“closedness 中段 + 两指间确认”无法直接等价到目标夹爪/姿态。需要目标自己的
   gripper baseline、抓取深度/高度和释放时机。
3. **对齐闭环不是抽象层能控制的**：UR10 transfer 第 2/3 轮连续 nudge 7 次修正、3 次 replan，
   common skill 写“至多一次修正”并没有被执行层阻断；对齐门/veto 后仍继续横向修正，直到
   预算耗尽或滑脱。需要规划/执行层的**修正循环断路器**，而不是只在 prompt 里提醒。
4. **目标本身还没学会**：3 轮内 scratch 与 transfer 都 0 成功（UR10 scratch 0/3、fr3 scratch 0/3）；
   零样本迁移要求目标能完成基础感知/抓取，当前目标基线还没过这道门槛；3 轮 adaptation 不够。

**下一步（按优先级）**：

1. **目标 onboarding/校准轮**：每个目标先做 1–2 轮只探索/标定的交互，自动记录该目标的
   “哪组相机能同时看清红/蓝块、双视角误差是否 <20px、空抓/夹住时的 gripper 基线、合适
   hover 高度”；作为目标专属记忆，源抽象只做先验。
2. **规划校验失败的回灌修复**：`two-view pixels disagree` 时把具体拒绝原因/像素误差回给
   LLM 让它换视角对/单视角重规划（而不是整轮失败，fr3 transfer r1 就浪费了一轮）。
3. **修正在环断路**：veto/一次修正后强制重新观察或重抓/重规划；禁止连续链式 nudge。
4. **先让目标 scratch 成功**（更多轮/校准/低层技能），再比较 transfer 的样本效率与精度；
   3 轮 1 seed 只是 pilot。当前结果支持“抽象公共知识提供先验，但不足以替代目标专属适应”。

## 5.5 执行四条建议：目标 onboarding 校准 + 规划拒绝回灌 + 修正断路器 + 5 轮 adaptation（2026-12-26）

### 5.5.1 实现了什么

1. **目标专属 onboarding / 校准（`onboard_embodiment`）**：每个 controller 在任何动作之前做一次
   纯视觉校准调用（不移动、不输出可执行步骤）；LLM 看当前图像 + 本体状态，返回目标专属
   `embodiment_profile`：每个相机里红/蓝块是否 clear/partial/absent、推荐的 pick/place 视角对、
   目标风险（遮挡/像素小/wrist 没看到方块）和校准备注。此 profile **只属于该目标，不导出、
   不跨机器人迁移**；规划/反思 prompt 以 `TARGET-SPECIFIC ONBOARDING/CALIBRATION` 注入，作为
   target prior。`--no-onboarding` 可关。
2. **规划校验拒绝回灌**：`plan_real` 的确定性校验修复循环从 2 次尝试增到 **3 次**；把
   `two-view pixels disagree` 等具体错误回给 LLM，并明确要求“不要重复被拒的相机对/像素；
   换一组两视角都清楚看到物体的相机或单视角兜底；不要猜桌面/背景像素”。原实现只有 1 次修复
   机会，fr3 曾两轮直接死在规划阶段。
3. **对齐修正断路器**：新增基准参数 `--max-align-corrections` / `--max-align-raises`，在
   controller 创建前写入 `LLM_ROBOT_MAX_ALIGN_CORRECTIONS/RAISES`；本轮两边都设为 **1/1**，
   与 `ReleaseInterlock` 的每 place 预算联动：一次修正后仍不对齐就不能无限链式 nudge，LLM 只能
   改走 raise/abort/replan。这是确定性安全预算，不替 LLM 选配方，防止“连续小修正→滑脱”。
4. **更多目标 adaptation 轮次**：目标每条件从 3 轮增到 **5 轮**，先看目标 scratch 能否学会，
   再比较 transfer 的首次成功轮次、成功率、精度与样本效率。

pilot6 命令：`--source-rounds 3 --rounds 5 --targets ur10:robotiq franka_fr3:robotiq --memory-scope abstract --max-align-corrections 1 --max-align-raises 1 --tag transfer_pilot6_onboarding_breaker`。

### 5.5.2 目标 onboarding 发现了什么（这个目标的真实约束）

- **UR10**：`pick_views=['front'], place_views=['front']`；overhead 被机械臂遮挡、wrist 当前看不到
  红/蓝块、front 里方块只有 ~10px，单视角像素误差会放大到数厘米。另一轮 onboarding 补充：
  wrist 要等臂靠近后才可用、overhead 在某些姿态才可用。这正是之前“照搬 wrist+front / overhead”
  会规划失败/点空的原因。
- **fr3**：`pick_views=['front','wrist'], place_views=['front','wrist']`；overhead 被臂遮挡；
  wrist 当前看不到红块、可能裁掉蓝块；front 方块同样只有 ~10px。
- **源 franka+robotiq** 也有自己的 onboarding profile（不迁移）。onboarding 只提供当前目标先验，
  不改变源抽象/公共技能的迁移范围。

### 5.5.3 重测结果：目标第一次成功，transfer 持平但更省动作

`artifacts/learning_transfer/transfer_pilot6_onboarding_breaker/`（`onboarding + repair×3 +
max corrections/raises=1/1 + abstract + 5 target rounds`）。

**源任务（onboarding + 断路器 + abstract，3 轮）**：

| 源轮 | 成功 | steps | replans | 对齐修正 | sim(s) | XY(mm) | Z(mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1/1** | 4 | 1 | 2 | 12.10 | 3.83 | −0.27 |
| 2 | **1/1** | 2 | 0 | 1 | 10.70 | 2.23 | −0.24 |
| 3 | **1/1** | 2 | 0 | 1 | 10.60 | 6.98 | −0.32 |

源 **3/3 成功**，第 2 轮即 2 steps/0 replans/1 correction/10.7s/XY 2.2mm；onboarding 与断路器
没有破坏源学习。

**目标重测（每条件 5 轮）**：

| 目标 | 条件 | n | 成功 | 首次成功轮 | 平均steps | 平均replans | 对齐修正 | sim(s) | 平均XY(mm) | TCP路径(m) | 多余横移(m) | 反转 | RMS jerk | 滑脱 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ur10:robotiq | scratch | 5 | **1/5** | **4** | 4.80 | 1.40 | 1.20 | 15.54 | 42.54 | 1.28 | 0.41 | 14.4 | 15.02 | 3.2 |
| ur10:robotiq | transfer | 5 | **1/5** | **4** | **3.60** | **0.80** | **0.40** | **13.35** | 58.81 | **1.14** | **0.30** | 14.2 | 16.08 | **2.4** |
| franka_fr3:robotiq | scratch | 5 | 0/5 | – | 7.00 | 2.40 | 0.00 | 19.80 | 226.36 | 5.92 | 3.79 | 16.4 | 70.74 | 4.0 |
| franka_fr3:robotiq | transfer | 5 | 0/5 | – | 4.20 | 2.60 | 0.40 | 19.47 | 529.59 | 7.93 | 5.16 | 19.2 | 98.26 | 4.4 |

逐轮 UR10：

- scratch：r1 XY 50.1（VLM 假阳性→外部信号 revise）、r2 100.0、r3 29.2、**r4 成功
  3.29mm（6 steps/2 replans/2 corrections/20.95s）**、r5 30.0。
- transfer：r1 XY 50.3（假阳性→revise）、r2 91.0、r3 93.0、**r4 成功 5.91mm
  （6 steps/2 replans/0 corrections/19.75s）**、r5 53.8（假阳性→revise）。
- **首次成功轮都是第 4 轮**：transfer 没有提前样本效率；但 transfer 在成功轮**少 2 次对齐修正、
  sim 略快 1.2s**；跨 5 轮均值 transfer 的动作/重规划/修正/仿真时间/路径/多余横移/滑脱都更低
  （steps 3.6 vs 4.8、sim 13.35 vs 15.54s、路径 1.14 vs 1.28m、滑脱 2.4 vs 3.2），
  但平均 XY 较差（58.8 vs 42.5mm，被 r2/r3/r5 拉高），成功率与首次成功轮持平。
- **fr3 仍 0/5**：scratch 均值 XY 226mm、transfer 530mm；transfer 在第一轮把方块碰飞
  （XY 1500mm），之后 135–495mm；transfer 的路径/横移/jerk 更差。onboarding 指出了 front 像素只有
  ~10px、wrist 初始看不到红块、overhead 遮挡，但这已经是目标本身的感知/抓取难点。
- **VLM 假阳性仍存在**：UR10 scratch r1、transfer r1/r5 都是 VLM 报成功但几何失败，外部二元信号
  都成功触发了 `revise`；fr3 本轮没有假阳性。5 轮里没有出现无止境 nudge：每 place 的修正/抬升
  预算受断路器限制（round 内 corrections 可>1 是多个 replan place 各一次）。

### 5.5.4 四条建议的效果判断

| 建议 | 结果 |
|---|---|
| 目标 onboarding / 校准 | **有效**：UR10 onboarding 直接指出“overhead 被遮挡、wrist 当前看不到红/蓝块、front 只有 ~10px”；这是之前盲目套 wrist+front 的根因。onboarding 后 UR10 首次成功（第4轮），fr3 也从之前必死变成 5 轮都能执行/更接近（但没成功）。 |
| 规划校验拒绝回灌（3 次尝试） | 本轮 **0 个规划错误**（pilot5 fr3 有 1 个 55px 规划失败）；回灌减少了整轮浪费，但无法弥补像素本身点错。 |
| 对齐修正断路器（1 correction / 1 raise） | 本轮 UR10 没有出现 pilot5 那种一轮 5 次连续 nudge 的失控；成功轮 transfer 0 修正；源 3/3 未受影响。 |
| 更多 adaptation 轮次（5） | **必要**：UR10 直到第 4 轮才首次成功；3 轮不够。transfer 与 scratch 首次成功同轮，但 transfer 平均动作更少；fr3 5 轮仍 0 成功，说明该目标需要更长/更基础的校准。 |

**本轮结论**：四条建议让**目标第一次真正学会成功**（UR10 第4轮，scratch 与 transfer 各 1/5），
但 **transfer 尚未表现出样本效率或成功率的优势**；它表现为“动作更省、轨迹略好、精度均值更差”
的局部信号。fr3 仍卡在目标感知/抓取本身。下一步应把 transfer 的正确定位从“零样本成功”改为
“目标 adaptation 的先验/正则”，并继续做目标校准和低层抓取改进。

## 5.6 继续优化提示词：机器人/三维空间/操作技巧知识 + 力矩与接触反馈（2026-12-26）

### 5.6.1 新增加的提示词知识

`REAL_ROBOT_SYSTEM_PROMPT` 新增一整节 **ROBOTICS, 3-D SPACE, CONTACT AND MANIPULATION
KNOWLEDGE**（所有规划/反馈/对齐/校验/反思/运动/onboarding 调用都会看到）：

- **三维几何/运动学**：base 坐标系与 TCP 中点；5cm 方块中心≈桌面+2.5cm、顶面≈桌面+5cm；
  pick 对准中心/中高，stack 对准目标**顶面中心**；像素是射线，单视角在平面上的像素误差会放大成
  数厘米；双视角要保证两个像素落在同一个物体；wrist 近但会裁切、front 广但方块小、overhead 常被
  机械臂遮挡；两视角不一致时换相机对，不要猜背景像素；相对小修正用 `move`；stack 最终要水平。
- **力矩/接触解读**：明确给出 qtorque（臂+夹爪关节力矩，N·m，带符号/噪声/重力）与
  gripper 各连杆净接触力世界向量、总接触力大小、接触连杆数、arm 连杆接触力；让 LLM 根据趋势判断：
  自由运动接近零 → 接触/受阻时力/力矩突升且运动停滞；夹住时持续指端接触+中段 closedness；
  夹爪仍闭合但接触力骤降/ closedness→1 提示滑脱；下降受阻且 +z 力升 → 桌面/目标支撑；
  arm 连杆侧向力突升 → 碰撞。强调**不要用单一阈值**，要结合图像、qd、closedness 和执行过程。
- **操作技巧**：
  - **Push micro-adjust（推微调）**：桌面方块偏 1–3cm 时，闭合夹爪沿所需水平向量短推，接触点在方块
    中心略下；分小步推、每步重看图、关注接触力/力矩；已叠好/已夹住/不稳定/看不见的方块不要推；
    夹住后的微调用闭合相对 `move`，不是 push。
  - **Tilt-to-approach / level-to-place（倾斜放置再慢慢归正）**：遮挡/净空不足/高物体时可小幅倾斜
    （约 5–15°）接近，放到目标附近后**慢慢回正/调平**再释放；下降慢、靠接触力上升判支撑；stack
    最终保持水平，不能斜着落到边缘；若控制器不支持姿态控制则跳过，用更高 hover/新视角代替。
  - grasp quality（夹住后小抬升重看图，边缘浅抓→重抓/推离障碍）、placement/recovery、速度原则。
- **低层 motion 的 rotation 真正可执行**：`LlmMotionPolicy` 之前解析 `rotation_rpy_rad` 但忽略它；
  现在把小幅 RPY 增量（单次 ≤0.35rad）转成目标四元数，调用 `sim.solve_ik(..., orientation=quat)`；
  姿态 IK 不可行时回退到位置/保持姿态 IK，不会让提案失效。高层 `move/place` JSON 没有 tilt 字段，
  所以倾斜只能走低层 motion 提案；prompt 明确说不要发明不支持的字段。
  - 低层 motion prompt 也说明 tilt/level 的使用与“接触力上升/运动停滞 → 停止下压/回退”的接触原则。
- **反思要求**：若力矩/接触力提供了信息，lesson/common_skills/abstract_principles 要引用**趋势证据**
  （如“夹爪闭合但接触力降到 0 → 滑脱”“下降停滞且 +z 力升 → 支撑接触”）；试过 push 微调/tilt 也要
  记录接触证据是否支持。

### 5.6.2 验证：力矩/接触反馈真的进入 LLM 输入且非零

（由 pilot7 的 `force_torque_stats` 验证；见下）

### 5.6.3 力矩/接触反馈确实进入 LLM 判断（pilot7 证据）

- 直接 probe（`transfer_probe8_force_stats`，1 轮 UR10）的 `force_torque_stats`：
  **gripper 接触力最大 192.5 N、4 个连杆接触、23 个非零采样**；arm 关节力矩峰值 124.4 N·m、
  gripper 力矩峰值 5.49 N·m。验证了传感器不是恒零、采样也不是空字段。
- LLM 在输出里明确引用了这些数值/趋势：
  - UR10 scratch r4 对齐门：*“red cube is still held between the pads (wrist view, **closedness 1.000
    with 154 N finger contact**), but … red cube on the table directly in FRONT of the blue cube”* →
    判定不释放、请求修正（力 + closedness + 图像联合判断）。
  - UR10 transfer r2：*“closedness 0.64, **98 N finger contact**, cube between pads in wrist view …
    hovers beside the blue cube … small -y shift needed”* → 依据接触 + 图像请求一次对齐修正。
  - UR10 transfer r4 反思：*“watch closedness and gripper contact force: a jump from mid-range toward
    fully closed with the cube no longer between the pads means it slipped”*；另一条：
    *“closedness jumped 0.64 -> 1.00 during the 0.6 s carry”*（夹爪接触丢失/滑脱）。
  - fr3 多条反思：*“closedness near fully-closed value, **finger contact force stays at zero**,
    and wrist image shows bare pads”* → 判空抓；*“mid-range closedness, finger contact”* → 判夹住。
  说明“反馈力矩让 LLM 自己判断接触情况”这一条已经做到，不是只把传感器塞进日志。

### 5.6.4 重测结果：接触推理变强了，但任务成功率没有提升

`artifacts/learning_transfer/transfer_pilot7_force_knowledge/`（同 pilot6：abstract + onboarding +
3 次规划修复 + 1/1 断路器 + 5 轮目标；新增 3D/机器人/操作技术知识 + 力矩/接触反馈 + tilt IK）。

**源任务（3 轮）**：r1 成功 4 steps/14.55s/XY 1.02mm；r2 成功 8 steps/17.20s/XY 9.33mm；
r3 首 pick `wrist+overhead` 两视角 23.9px 不一致、空抓失败（1 step/3.95s）。源 **2/3**（pilot6 3/3）。

**目标（每条件 5 轮）**：

| 目标 | 条件 | 成功 | 首次成功轮 | 平均steps | 平均replans | 对齐修正 | 平均sim(s) | 平均XY(mm) | 平均路径(m) | 平均多余横移(m) | 平均反转 | 平均jerk | 平均滑脱 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ur10:robotiq | scratch | **1/5** | **2** | 7.4 | 3.0 | 1.0 | 16.89 | 48.66 | 1.54 | 0.50 | 16.6 | 15.86 | 10.0 |
| ur10:robotiq | transfer | 0/5 | – | 5.2 | 2.0 | 1.0 | 8.72 | 77.21 | 1.07 | 0.30 | 11.6 | 25.00 | 8.2 |
| franka_fr3:robotiq | scratch | 0/5 | – | 6.6 | 3.0 | 0.4 | 26.27 | 172.97 | 7.53 | 5.11 | 21.2 | 75.27 | 4.0 |
| franka_fr3:robotiq | transfer | 0/5 | – | 4.2 | 2.6 | 0.0 | 18.35 | 352.27 | 6.87 | 4.09 | 16.4 | 72.03 | 2.8 |

读法：

- **UR10 scratch 首次成功轮从 pilot6 的第 4 轮提前到第 2 轮**（r2：8 steps/3 replans/1 correction/
  25.45s/XY 12.67mm；但 VLM 判 False，属假阴性）；可是 5 轮均值更差（slips 10 vs 3.2、
  sim 16.89 vs 15.54、steps 7.4 vs 4.8）；**UR10 transfer 从 pilot6 的 1/5 变成 0/5**：
  r2 XY 11.28mm 但 z 偏 +40mm（夹住/悬在目标上方，未真正叠上）、r5 视觉得验 JSONDecodeError
  浪费一轮。
- **fr3**：scratch/transfer 仍 0/5；scratch r2 XY 27.83mm 但 z +41mm；transfer 均值 XY 352mm，
  仍卡在空抓/碰飞。相对 pilot6，fr3 的 XY 均值略好（scratch 226→173mm、transfer 530→352mm），
  但成功率仍 0。
- **VLM 假阳性本轮为 0**（pilot6 有 3 次 UR10 假阳性 + 外部信号修正）；pilot7 没有触发外部信号，
  但出现 1 次假阴性（成功轮 verified=False）。说明更多接触/几何知识让视觉判断更保守，但不稳定。
- **push 微调 / tilt 再归正**：本轮日志里没有观察到实际采用 `push` 或低层 rotation 的动作；虽然
  提示词已经给出、tilt IK 已可执行（单次 RPY ≤0.35rad），但 LLM 在 stacking 任务中仍主要选择
  pick→place→对齐修正。需要后续看 plan 级别是否明确允许/鼓励在“偏 1–3cm 的桌面方块/边缘目标”
  场景下试 push/tilt，并记录是否采用。

**结论**：展开提示词 + 真实力矩/接触反馈后，**LLM 的接触判断证据显著变强**（能引用 154N/98N/0N
接触、closedness 跳变、空抓；对齐/反思更会按接触+图像联合决策）；但**任务成功率没有提升**：
UR10 scratch 首次成功提前但均值更差、transfer 0/5、fr3 仍 0/5。问题不只是“提示词少了”，还包括
目标相机的 10px 分辨率/遮挡、执行层的抓取/对齐动作，以及“力可以很大但物体在桌面/被挤压”这类
接触语义校准；提示词是必要输入，但不能独自保证成功。

## 6. 局限与下一步

- pilot1–4 每格 2 轮、pilot5 每格 3 轮、pilot6 每格 5 轮，1 个 seed，目标 n 小；这是 pilot，不是显著性结论。
- 源 `stack` 成功判据是“红块在蓝块上”几何条件；与 env 自带 `sim_task_success` 并存但分开记录。
- VLM 最终校验对 UR10 在 pilot1 4/4 假阳性、pilot3 scratch 仍 2/2 假阳性；仅加严“上层方块必须
  居中落在下层顶面”的 verify prompt 不足，必须用独立几何指标做外部分级验收（本轮已用）。
  `--external-failure-signal` 能把假成功转成失败反思（pilot4：playbook 从 speed_optimize 改 revise，
  下一轮 VLM 不再假阳性），但真实机器人需要独立视觉/夹爪/人类验收，不能把 `verified_success` 当成功。
- 跨构型零样本语义迁移目前未成立：common_skills 让**源学习 3/3**；pilot6 加 onboarding/断路器/
  5 轮后 UR10 双条件首成（各 1/5，第4轮）；pilot7 加 3D/操作知识 + 力矩/接触反馈 + tilt IK 后
  源 2/3、UR10 scratch 1/5（首次第2轮）但 transfer 0/5、fr3 0/5。接触推理证据变强，成功率未升。
  公共知识/接触反馈是必要输入，不是充分条件；目标感知/夹爪校准、动作层与更多 adaptation 仍是瓶颈。
- `ability` 多指手和 `umi` 1-DOF 的夹持物理不同；`ability` 0/2 且 transfer 更差；`umi` scratch
  0/2（路径 23m、反转57）且 transfer 两次 GLError 无效，不作为迁移结论。

## 7. 验证与日志

- `tests/test_transfer_learning_metrics.py`：3 项纯指标单测（堆叠成功/XY-Z 误差；TCP 路径/多余横移/
  方向反转/jerk；arm:gripper 解析）。
- `tests/test_retry_runner.py` 7 项含语义记忆 `export_memory()/import_memory()`（playbook/
  common_skills/abstract_principles/rules/lessons，不含坐标/target/conversation/outcome）与
  common_skills/abstract_principles 解析、空间避让匹配与 402/停滞护栏。
- 全量收集 **414 项**：**412 passed / 2 failed**（均为已知 OpenGL 清理 flake；分别单独重跑
  1 passed，25.96s / 30.41s），覆盖率 **79.65%**（13508 statements）；日志
  `artifacts/logs/pytest-spatial-final.log`。
- 本次实际运行结果：`artifacts/learning_transfer/{transfer_pilot_1225,transfer_pilot2_playbook_only,transfer_pilot3_common_skills,transfer_pilot4_external_signal,transfer_pilot5_abstract_principles,transfer_pilot6_onboarding_breaker,transfer_pilot7_force_knowledge,transfer_probe8_force_stats}/SUMMARY.md`
  及对应 `results.json`（含每轮 TCP trace、事件、playbook、common_skills、metrics）。
- 运行环境：桌面 UI 正在运行时 quadrants 默认缓存被占用，基准需设
  `QD_OFFLINE_CACHE_FILE_PATH=artifacts/qdcache_test`（仅测试/实验用途）。
