# RoboDojo / XR Harness 测试基准：严格对齐与完成情况审计

**对标对象**：[XR Harness 页面](https://x2robot.com/en/pages/xr-harness) 上的
**RoboDojo benchmark 表**（截图，2026-12-24 取自该页），以及其 42 个任务的
RoboDojo 官方协议。不是 ManipArena 真机榜。

**固定参考**：xr-harness commit `d3c8a87997ce61d383eea0598a5e6499f31431d8`；
RoboDojo 公开规则快照 `data/robodojo/public_rules.json`（原取 xr-harness
`xr-cerebellum/cerebellum/platform/launch/robodojo_public_rules.json`，
该快照标注 `retrieved_at=2026-11-15`）。

## 0. 严格结论（先说结果）

**ActLLM 当前不能提交或报告 RoboDojo 的 SR / Score，也不能把自己放进图中的对比表。**
原因不是“分低”，而是**根本还没有 Run 过这个基准**：

- **42 个 RoboDojo 仿真任务中，ActLLM 可执行：0 / 42**；
- **XR Harness 口径的 252 个 episode：0 / 252 已执行，0 个有效评分**；
- **无 SR / Score 可报告；`score_available=false`、`comparable_to_xr_harness_table=false`**；
- 15 项严格验收检查：**3 met / 3 partial / 9 missing**，全部 `met` 都属于**协议/工具层**，
  没有任何一项属于“已跑出结果”的评测层；`execution_ready=false`。

已落地的是**可验证的协议对齐工具**（不是分数）：

| 已实现 | 证据 |
|---|---|
| 42 任务目录 + 5 能力维度 + 公开分段评分梯 | `data/robodojo/public_rules.json`：Generalization 12 / Precision 8 / Long-Horizon 8 / Memory 6 / Open 8；38/42 有公开 0–100 阶梯，4 个任务在公开快照中缺少阶梯、须以官方 `get_score()` 为准 |
| XR Harness 252-episode 排程 | `xr_harness_252`：42 tasks × 6 episodes = 252；3 seeds 各 84；standard 216 / random 36；12 个 Generalization 任务每个 seed 为 standard+random，其余 30 个任务每个 seed 为两个 standard episode |
| 官方完整 6,300-episode 排程 | `official_full_6300`：42 tasks × 150 episodes；每 seed 2,100；Generalization 每 seed 25 standard + 25 random，其余每 seed 50 |
| 严格逐 episode 校验与宏平均 | 缺/重/多 episode 报错；非法 rubric 档位报错；`success ↔ 100 分` 一致性检查；invalid 必须带原因且不计入分母但计入报告；per-task → per-dimension → overall 宏平均 |
| 两种 Avg 口径显式分开 | **Agent Track 4 维均值（不含 Open）** 与 **XR 页面 5 维均值（含 Open）** 分开输出，不能混用 |
| CLI + 审计产物 | `llm-robot robodojo protocol / audit / score`；JSON 见 `artifacts/robodojo/alignment_audit.json` 与 `protocol_overview.json` |
| 协议测试 | `tests/test_robodojo_protocol.py`：20 项全部通过，包括协议、聚合、负例、CLI 与“不得编造分数”的审计断言 |

完整审计 JSON：[artifacts/robodojo/alignment_audit.json](../artifacts/robodojo/alignment_audit.json)；
协议概览：[artifacts/robodojo/protocol_overview.json](../artifacts/robodojo/protocol_overview.json)；
252 条逐 episode 排程清单：[artifacts/robodojo/eval_plan_252.json](../artifacts/robodojo/eval_plan_252.json)。

## 1. 这个基准到底怎么测

### 1.1 任务与指标

- RoboDojo 包含 **42 个仿真任务**，分为 5 个能力维度：Generalization 12、Precision 8、
  Long-Horizon 8、Memory 6、Open 8；另有 18 个真机任务（本次未涉及）。
- 每个任务是一个**长程、可分段**的操作任务，具有任务专属的 0–100 分段评分梯
  （例如 `fold_clothes`: 0 / 20 / 100；`arrange_largest_number`: 0 / 5 / 15 / 25 / 30 / 40 / 100）。
  官方 RoboDojo 文档/论文说明：**Score** 是分段进度（0–100）；**SR** 是全任务完成率（0/1）；
  两者不能互换。
- 图中 XR Harness 数据行：**252 episodes/model**，表脚注为
  “42 tasks × 3 seeds × 2 layouts (standard + random for 12 generalization tasks)”。
  按 30 个单布局任务每 seed 2 次 + 12 个配对 Generalization 任务每 seed
  standard 1 次 / random 1 次：`30×3×2 + 12×3×2 = 252`。每个任务 6 个 episode。
- **官方完整评测不是 252**：官方是 42 tasks × 50 episodes × 3 seeds = **6,300 episodes**
  （Generalization 每个 seed 25 standard + 25 random）。xr-harness 自己的文档也说明
  “252-case local catalog is not the full official evaluation suite”。
  `llm-robot robodojo protocol` 同时给出两种排程，避免把 252 结果冒充官方全量。
- **Avg 口径不一致，必须显式区分**（本页图中可直接复算验证）：

  | 行 | 页面 Avg（含 Open，5 维） | 按官方 Agent Track 排除 Open（4 维） |
  |---:|---:|---:|
  | XR Harness · GPT-6.3 Astra | 90.84% / 93.60 | **92.19% / 93.87** |
  | XR Harness · GPT-6 Astra | 68.33% / 74.07 | **69.27% / 75.48** |
  | XR Harness · DeepSeek V4.1 Flash | 38.06% / 45.56 | **37.67% / 45.89** |
  | RoboDojo 官方榜 · GPT-6 Astra | 20.36% / 27.63（Open 列为 —，行本身即 4 维） | — |
  | RoboDojo 官方榜 · DeepSeek V4.1 Flash | 0.84% / 2.12（Open 列为 —，行本身即 4 维） | — |

  即：XR Harness 自评行把 Open 算进 Avg，而官方榜行把 Open 留空并按四维平均。
  如果拿我们的结果与官方 Agent Track 比，必须报 **4 维均值 + Open 单列**；
  只有在重现 XR Harness 页面口径时才报 5 维均值，并注明包含 Open。
  Open 维度的 8 个任务在 Agent Track 平均中权重大（5 维时占 1/5），不能直接对齐两种 Avg。

### 1.2 图中参考结果（仅作口径校准，不是 ActLLM 的结果）

| 来源 | 模型 | Gen SR/Score | Precision SR/Score | Long-Horizon SR/Score | Memory SR/Score | Open SR/Score | Avg SR/Score |
|---|---|---:|---:|---:|---:|---:|---:|
| XR Harness | GPT-6.3 Astra | 91.67 / 93.61 | 85.42 / 86.04 | 91.67 / 95.83 | 100.00 / 100.00 | 85.42 / 92.50 | 90.84 / 93.60 |
| XR Harness | GPT-6 Astra | 56.94 / 62.50 | 64.58 / 69.90 | 58.33 / 72.29 | 97.22 / 97.22 | 64.58 / 68.44 | 68.33 / 74.07 |
| XR Harness | DeepSeek V4.1 Flash | 23.61 / 27.92 | 20.83 / 31.77 | 22.92 / 40.52 | 83.33 / 83.33 | 39.58 / 44.27 | 38.06 / 45.56 |
| 官方榜 | GPT-6 Astra | 30.50 / 33.36 | 4.00 / 12.65 | 8.25 / 21.45 | 38.67 / 43.04 | — | 20.36 / 27.63 |
| 官方榜 | DeepSeek V4.1 Flash | 1.67 / 2.42 | 0.00 / 1.75 | 0.00 / 2.12 | 1.67 / 2.17 | — | 0.84 / 2.12 |

`tests/test_robodojo_protocol.py::test_reference_table_shows_why_average_scope_matters`
锁定了上面 5 维/4 维复算（90.84 vs 92.19；93.60 vs 93.87）。

## 2. 严格对齐清单：15 项检查的 ActLLM 现状

状态：`met` = 已对齐；`partial` = 部分；`missing` = 缺失。
完整逐条证据、缺口和优先级见 [alignment_audit.json](../artifacts/robodojo/alignment_audit.json)。

### 2.1 协议/工具层（4 项：3 met / 1 partial / 0 missing）

| ID | 要求 | 状态 | ActLLM 证据 | 仍缺 / 说明 |
|---|---|---|---|---|
| P1 | 42 任务目录、5 维度、公开评分梯 | met | `data/robodojo/public_rules.json`；42 tasks；12/8/8/6/8；38/42 完整阶梯 | 目录不是可执行环境；4 个任务公开快照缺阶梯 |
| P2 | 252-episode XR 排程（3 seeds、12 对 standard/random） | met | `build_episode_schedule('xr_harness_252')`；252 episodes、每 seed 84、standard 216/random 36 | 只生成排程，未执行仿真 |
| P3 | 每任务 0–100 分段评分验证 | partial | 38/42 有公开 0–100 阶梯；4 个（`sweep_blocks`, `pour_balls_into_vase`, `put_bottles_into_dustbin`, `swap_blocks`）仅接受评测值并标记 fallback | 无官方 `get_score()`，无法验证这 4 个的 tier 合法性 |
| P4 | SR/Score 聚合；Agent Track 4 维与页面 5 维清楚分离 | met | `summarize_results` 严格检查 252/6300 完整性、重复/缺失/额外、rubric、success↔100、invalid 记录；task→dim→overall 宏平均；两种 Avg 同时报告 | 没有任何真实 episode 结果可喂入 |

### 2.2 运行/证据层（11 项：0 met / 2 partial / 8 missing）

| ID | 要求 | 状态 | ActLLM 证据（当前代码/环境） | 缺口 |
|---|---|---|---|---|
| R1 | 官方 RoboDojo 仿真运行时（Isaac Sim/IsaacLab/cuRobo/官方资产） | missing | `isaaclab`/`isaacsim`/`robodojo` 均不可导入；ActLLM 是 DexSuite/Genesis CPU 栈 | 安装固定版本运行时与官方资产；先验 1 task × 1 seed |
| R2 | 双臂 ARX-X5（两条臂、两个 gripper） | missing | 目录是 `SINGLE_ARM_ENVS`（11 个单臂环境）；`DexSuiteSim` 只有单臂 `arm_dof`；源码无 `right_arm`/bimanual 实现 | RoboDojo 任务要求在描述中反复出现 “both grippers / both arms”；需要双臂运动学、动作空间、双臂协调 |
| R3 | 42 个 RoboDojo 任务环境接通 | missing | **0/42** 可执行；现有 7 个标准套件任务（planar 3-DOF）与 RDE 任务都不是 RoboDojo 任务 | 不能靠自行重命名 7 个任务来“凑 42”；需接入官方任务/场景/资产 |
| R4 | LLM 输入只使用允许的真机观测（RGB/标定状态）；无 simulator ground truth / scorer 泄漏 | **partial** | **默认 `LLM_ROBOT_INPUT_MODE=robot` 已只发送 RGB 图像 + q/qd/gripper/TCP/time/workspace（`real_prompts.py` + `RobotObservation`），规划器不再收到 `obs.targets` / target colors / graspable / sizes / `task_success` / `env_name`；`images_used_for_planning=True`**。旧 oracle LLM 路径仍可 opt-in（`LLM_ROBOT_INPUT_MODE=oracle`）；executor 内部的抓取成功判定/释放支撑高度仍读取仿真物体状态 | 关闭 executor 内部的仿真物体依赖并把 legacy oracle 路径排除在榜单运行之外；在官方 RoboDojo RGB/7-tool harness 上评测。详见 [REAL_ROBOT_INPUT.md](REAL_ROBOT_INPUT.md) |
| R5 | Agent 7 工具面（MCP）或 XPolicyLab policy server 适配 | missing | 无 `robot_describe`/`robot_get_obs`/`execute_action`/`execute_policy` 等工具；无 XPolicyLab/RoboDojo server；只有内部 Python API（`DemoController`/`AgentSession`） | 按官方协议暴露 7 工具 + skill 允许列表，或实现 XPolicyLab 的 policy package/server |
| R6 | 每条任务官方 native step 上限 + wall-clock 预算 | missing | 仅有通用 `max_chunks=600`、`max_phase_seconds=15`、录制 `max_ticks=4000` 等；没有 RoboDojo 每任务 native 步数或 100–180 分钟评测预算 | 使用官方 step limit；墙钟从环境准备前开始计；超时按失败记录 |
| R7 | 3 个 eval seed × layout banks；12 个 Generalization 配对 standard/random | missing | `run_suite` 只跑一遍任务；`seed` 只影响 expert 采样；没有 reset/layout bank 加载、随机布局、domain randomization | 需要官方 layout 文件/重置 seed、3 个 seed、paired 布局；否则 252 无法生成真实 episode |
| R8 | 每 episode 全新会话/记忆（无跨 episode memory） | partial | benchmark runtime 全程复用；`DemoController` 有意保留多轮会话（适合 UI，但不是全新 episode harness）；已有 `reset` | 需要 252 个全新会话/工作区；不跨 episode 记忆；同任务多轮交互的规则另定 |
| R9 | 官方结果产物：`native_success`、`native_score_raw`、validity/failure reason、录像、逐 episode trace、一次评分 | missing | 当前 `SuiteReport` 记录 step success/chunk/trace，不是 RoboDojo 原生评分字段，无 recording/video、无 invalid 分类，也没有官方 `get_score()` | 读一次官方分数、录全部 episode（失败也留档）、归档证据，禁止静默丢弃/重跑 |
| R10 | 252 个完整有效 episode 已执行并报告（或官方 6,300） | missing | **0/252**；没有跑过 RoboDojo，未产生 SR/Score | 这是进入任何对比表的门槛；需 R1–R9 先落地 |
| E1 | 官方/榜单可提交结果（冻结系统、版本、可复现记录） | missing | 未开始：无 RoboDojo profile、无 XPolicyLab 打包、无提交/榜单条目 | 官方环境跑完 + 冻结系统/版本披露 + XPolicyLab 提交 |

**完成情况合计**：`checks_total=15`，`met=3`，`partial=3`，`missing=9`；
protocol 3/1/0；runtime 0/2/8；evidence 0/0/1。
`protocol_tooling_complete=false`（P3 部分）、`execution_ready=false`、`score_available=false`。

## 3. 五个能力维度：ActLLM 的现有覆盖与差距

| 维度 | RoboDojo 任务数 | ActLLM 可运行任务 | ActLLM 现状 | 严格差距 |
|---|---:|---:|---|---|
| Generalization | 12 | 0/12 | DexSuite 固定场景；reach/pick-place 等少数指令变体；无布局/材质/光照/背景/目标分布 shift | 没有标准/随机配对布局；没有 official layout bank；没有 3 seed；没有视觉泛化 |
| Precision | 8 | 0/8 | 平面 reach 的误差阈值、抓取/放置距离检查；无插孔/拧螺丝/倒球/叠塔等接触精密任务 | 没有接触丰富操作、没有 mm 级定位任务与对应 rubric/物理验收 |
| Long-Horizon | 8 | 0/8 | 单次指令最多有限步规划与重规划；标准套件是短程 pick/place/stack；没有 tic-tac-toe、整理桌面等长程序列 | 没有长程任务环境、分层子目标进度、任务级 0–100 分段记分与 native step budget |
| Memory | 6 | 0/6 | `DemoController` 保留多轮对话；`AgentSession` 有反馈历史；但这是控制台会话，不是 RoboDojo 的记忆任务与 episode 隔离评测 | 没有 cover/swap/imitate sequence 等记忆任务；没有每 episode 新会话 + 无跨 episode memory 的正式协议 |
| Open | 8 | 0/8 | 有 DeepSeek/规则规划与简单颜色/相对位置理解；无开放词表视觉定位；规则 fallback 依赖预先给的目标字典 | 没有从 RGB 识别开放词表对象的能力；Open 不参与官方 Agent Track Avg，只能在 5 维页面对比时单列 |
| **Total** | **42** | **0/42** | 可复用的只有动作专家/规划器/运行时等通用组件 | 不能用自己的 7-task suite、RDE 或 DexSuite 分数替代 RoboDojo |

补充说明：ActLLM 的 `standard_suite` 是 **7 个任务**（reach/pick_place/stack/lift/push/
pick_place_mug/pick_place_fruit 等），另有 RDE overlay；它们不是 RoboDojo 42 题，
也没有 RoboDojo 的分段 rubric、3 seeds、paired layouts、官方 native step limit 或
`native_success/native_score_raw` 字段。**两者不可直接换算或对比。**

## 4. 已有可复用的基础（不计入上述完成项）

- `FlowActionExpert` + action-chunk 运行时：动作生成/闭环控制可复用于未来 RoboDojo policy adapter。
- DeepSeek System-2 planner + feedback/verify + rule fallback：可用于任务分解，但当前依赖
  oracle 目标字典，不能直接作为 RoboDojo Agent 的观测/工具层。
- `AgentSession` / `DemoController` / UI 快照架构：可做评测运行器外壳，但需要按 episode 隔离。
- LeRobot v3.0-aligned 表格数据集、CLI、审计/性能门禁/测试基础设施：可记录和复核 episode，
  但缺少 RoboDojo 要求的录像与官方结果 schema。
- 这些资产**不改变 `execution_ready=false` 的结论**：它们是可复用组件，不是 RoboDojo 兼容层。

## 5. 本轮实际新增的工具与验证

### 5.1 代码

- `src/llm_robot/benchmarks/robodojo.py`：目录/排程、rubric 校验、聚合、审计；仅标准库，
  不导入 torch/PySide6/DexSuite（`benchmarks/__init__.py` 改为惰性导出，`robodojo protocol`
  保持轻量）。
- `data/robodojo/public_rules.json` + `data/robodojo/README.md`：公开规则快照与来源说明。
- `src/llm_robot/cli.py`：新增 `robodojo protocol|audit|score`；`cmd_robodojo` 不加载动作专家。
- `tests/test_robodojo_protocol.py`：20 项协议/负例/CLI/审计测试。
- 生成物：`artifacts/robodojo/alignment_audit.json`、`protocol_overview.json`。

### 5.2 命令

```powershell
cd C:\Users\20311\Desktop\actllm
$env:PYTHONUTF8 = '1'

# 1) 目录与两种排程
.\.venv\Scripts\llm-robot.exe robodojo protocol

# 2) 严格完成情况审计（JSON + 终端摘要）
.\.venv\Scripts\llm-robot.exe robodojo audit --out artifacts\robodojo\alignment_audit.json

# 3) 严格校验一份完整结果并聚合 SR / Score
#    results JSON: {"episodes": [{"task_id": ..., "seed": 0, "layout": "standard",
#                                 "trial": 0, "success": true, "score": 100.0,
#                                 "valid": true, "failure_reason": ""}, ...]}
.\.venv\Scripts\llm-robot.exe robodojo score artifacts\robodojo\results.json `
  --profile xr_harness_252 --out artifacts\robodojo\summary.json

# 4) 协议测试
.\.venv\Scripts\python.exe -m pytest tests\test_robodojo_protocol.py -q
```

`score` 的严格行为：必须恰好覆盖 252（或 6,300）个 episode；缺、重、多都报错；
rubric 档位必须合法（38/42 可逐档校验，4 个 fallback 任务按 0–100 接受并明确标记）；
`success` 必须与 100 分一致；invalid 必须带 `failure_reason`、不能带分数、计入 invalid 但不进
SR/Score 分母；聚合按 **task → dimension → overall** 宏平均，并同时返回 5 维与 4 维 Avg。
这意味着：**只要拿到真实 RoboDojo 逐 episode 结果，我们就可以不造假地计算上表中的口径**。

**全量验证（2026-12-25 拉取最新 runtime/安全/运动策略模块与任务级重试后）**：`tests` 全量收集
**407 项**；带覆盖率运行 **405 passed, 2 failed, 40 warnings in 382.84s**（2 个 failed 为
Genesis/OpenGL 清理 flake，单独重跑均通过；`llm_robot.benchmarks.robodojo` 行覆盖 91%，
全仓 79.81%，12784 statements）；20 项 RoboDojo 测试全部通过，此前回归无失败。日志：
`artifacts/logs/pytest-retry-reflection-final.log`（最新）、
`artifacts/logs/pytest-video-compression.log`、
`artifacts/logs/pytest-robodojo-alignment.log`（RoboDojo 单独加入时）。

## 6. 要真正拿到可比分数，下一步必须做什么

按优先级，都是“能力/运行”工作，不是再加几个 mock 测试：

1. **P0 — 接入官方运行时**：按 RoboDojo 安装文档固定 Isaac Sim/IsaacLab/cuRobo 与官方资产，
   先在一个 task × 一个 layout 上跑通 reset → observation → action → `get_score()`；
   记录版本和资产 hash。当前 Windows 机器未安装这些依赖，且 RoboDojo 官方栈通常要求 Linux/GPU。
2. **P0 — 做真正的 RoboDojo policy / agent 适配层**：选择 XPolicyLab policy server 或官方
   7-tool MCP；接入 ARX-X5 双臂动作空间（两条臂 + 两个 gripper）并输出官方格式的
   observations/actions。不能再用 `SINGLE_ARM_ENVS` 的平面 3-DOF 动作空间。
3. **P0 — 去掉 oracle 观测**：当前 `obs.targets`/颜色/可抓性来自模拟器；必须改为从允许的
   RGB/标定状态中感知（或合法工具查询），并在任务描述层面不按 task/seed/layout 分支。
4. **P0 — 实现 252-episode harness**：加载 3 个 seed×layout bank；12 个 Generalization
   任务 standard/random 配对（其它 30 个每 seed 两个 episode）；每 episode 全新会话；
   官方 native step 上限 + wall-clock 预算；记录每个失败/无效 episode，不允许静默丢弃或重跑；
   只在 episode 末尾读取一次官方 `get_score()`。
5. **P1 — 归档与报告**：`native_success`、`native_score_raw`、validity/reason、动作/录像/trace、
   worker/资产版本；报告同时给出 4 维 Agent Track Avg 与 Open 单列；如重现 XR 页面再加 5 维 Avg
   并注明包含 Open；官方全量另报 6,300-episode 结果，不能用 252 冒充全量。
6. **P1 — 提交/可复现披露**：冻结 checkpoint/代码版本，按 XPolicyLab 提交规范提交，保存
   官方复评证据；对开发中试跑与最终冻结结果分开披露。

## 7. 参考

- XR Harness 页面（图中 RoboDojo benchmark 表）：<https://x2robot.com/en/pages/xr-harness>
- RoboDojo 官方文档：<https://robodojo-benchmark.com/doc/>
- RoboDojo 论文：<https://arxiv.org/abs/2607.04434>（42 个仿真任务、5 维度、分段得分）
- RoboDojo 公开任务描述/评分梯：<https://robodojo-benchmark.com/leaderboard/detail-description>
- XR Harness 仓库（252-case 提交边界与评测规则）：<https://github.com/X-Square-Robot/xr-harness>
  - `deploy/robodojo/submission/README.md`：252-case local catalog 不是官方完整评测集
  - `xr-cerebellum/cerebellum/platform/launch/robodojo_public_rules.json`：公开任务/评分梯快照
- Agent Track 协议（第三方整理，用于核对 4 维 Avg、252/6300、fresh memory 与预算规则）：
  <https://raw.githubusercontent.com/tmlr-group/AlphaApollo/7de696d9e4725ee5faf141cd255a9c189336c596/docs/domains/robotics/eval_setting.md>
- XR Harness 测试标准对照（上一轮）：[XR_HARNESS_TEST_ALIGNMENT.md](XR_HARNESS_TEST_ALIGNMENT.md)

---

**最终表述**：本轮把 RoboDojo 的**评测协议与缺口审计**严格对齐了，并提供了 20 项测试、
可执行的 `robodojo` CLI 工具与完整 15 项审计 JSON；但 **ActLLM 在 RoboDojo 上的完成度是
“0/42 任务可运行、0/252 episode 已执行、无 SR/Score 可比”**，不是某个低分。要出现可对比的
数字，必须先完成 §6 的运行时/具身/无特权观测/252-episode harness 工作。
