# 任务级重试 + 反思技能（Retry-with-Reflection）压力测试

> 2026-12-25。目标：重试次数可配置（默认 50）、失败后让 LLM 反思出
> `refined_skill`，下一轮带着 skill memory 重试并成功；覆盖全部环境与机械臂，
> 并用方块堆叠等复杂任务验证。

## 1. 重试语义（可配置，默认 50）

| 项 | 值 |
|---|---|
| 配置 | 环境变量 `LLM_ROBOT_MAX_RETRIES`，CLI `--retries`；`benchmarks/retry_matrix_bench.py --retries` |
| 默认 | **50 次重试**（即首次尝试失败后最多再试 50 次；总尝试上限 **51**） |
| 设置 0 | 只尝试 1 次（禁用重试） |
| 单轮步骤重规划 | 仍由 `--max-replans`（默认 3）控制；与任务级重试分开 |
| 成功判据 | 真实机器人默认 `verified`（VLM 最终校验）；benchmark 可用 `task_success`（仿真独立评分，**不进入规划**） |
| 重试前动作 | 同 seed 重置场景，但**保留** `lessons`、`skill_refinements`、`skill_memory`、`scene_memory`、`round_history`、`conversation`、`turn_count`；清空本轮执行状态与 `visual_context` 参考帧 |
| 反思 | 每轮结束本来就必做 `reflect_real`（成功/失败/abort 都做）；失败轮产出 `refined_skill` 写入 skill memory。若 `task_success` 判失败但 VLM 误判成功，则只发送一个**二元** “external completion check: NOT achieved” 重试信号，触发一次失败导向反思；不发送任何坐标/目标名/仿真标志 |
| 控制指标 | `failure_then_success`（失败后最终成功）、`reflection_helped`（失败尝试产生了新 `refined_skill` 且后续成功） |

实现：`agent/retry_runner.py`（`run_with_retries` / `retry_outcome`）、
`DemoController.reset(keep_memory=True)`、`reflect_external_failure()`（仅二元失败信号）、
CLI `agent-run --retries --success-criterion`、`benchmarks/retry_matrix_bench.py`。

## 2. 运行方式

```powershell
# 默认 50 次重试，真实多模态 + 反思；pick_place 已验证“1 次失败→反思→第 2 次成功”
.\.venv\Scripts\llm-robot.exe agent-run "Pick up the white cube and place it on the red goal marker." `
  --env pick_place --mode deepseek --retries 50 --success-criterion task_success `
  --out artifacts\retry_matrix\pick_place_retry.json

# 复杂堆叠 + 反思重试（默认 50；用户可用 --retries 限制）
.\.venv\Scripts\llm-robot.exe agent-run "Stack the blue cube on the red cube, then stack the green cube on top of the blue cube." `
  --env stack --mode deepseek --retries 50 --success-criterion task_success

# 组合矩阵（11 环境 × 16 机械臂；默认 --retries 50，success=task_success）
.\.venv\Scripts\python.exe benchmarks\retry_matrix_bench.py --envs all --manipulators all --retries 50
# 只做组合兼容性（无 LLM/API：加载环境+3 相机+标定）
.\.venv\Scripts\python.exe benchmarks\retry_matrix_bench.py --compat-only --envs all --manipulators all
# 仅堆叠 × 全机械臂；全环境 × franka
.\.venv\Scripts\python.exe benchmarks\retry_matrix_bench.py --envs stack --manipulators all --retries 5
.\.venv\Scripts\python.exe benchmarks\retry_matrix_bench.py --envs all --manipulators franka --retries 3
```

**为什么本地 `.env` 覆盖 alignment 设置**：拉取最新代码后，对齐门默认
`LLM_ROBOT_ALIGN_THINKING=1`（thinking）且单次 20s 超时；真实 `deepseek-flash`
对齐思考经常 >20s，pilot 中触发 `DeepSeek transport error: read timed out` /
`finish_reason=length`（4096 预算），默认参数下重试被 API 可用性而非 skill 卡住。
`.env.example` 仍保留代码默认（thinking=1、20s、4 次修正/2 次抬升）；长重试矩阵在本机
`.env` 临时覆盖为 `ALIGN_THINKING=0, ALIGN_TIMEOUT_S=30, ALIGN_MAX_RETRIES=1,
MAX_ALIGN_CORRECTIONS=2, MAX_ALIGN_RAISES=1`，与 `retry_runner` 语义无关，仅为可完成
实验。真实部署应优先修复对齐调用超时（更高 timeout/预算或更稳模型），不要用重试掩盖。

## 3. 关键真实结果：反思后通过

### 3.1 pick_place：第 1 次失败 → 反思 → 第 2 次 task_success=True

`artifacts/retry_matrix/pilot_pick_place_franka.json`（`--retries 4`，`task_success` 判据）：

- attempt 1：`task_success=False, verified=False`，8 steps、3 replans、84.26s。失败原因：
  释放互锁因 XY 误差 24.3mm > 15mm 否决 4 次；VLM 记录“重复 -y 修正把方块抖落”。
  反思产出 3 条 refinement：`move`（一次性应用剩余偏移，不要连续 3cm 修正）、
  `pick`（滑落方块用当前 wrist+front 双视角重抓）、`place`（互锁小 XY 误差时应用一次剩余
  偏移并重新 place，不要 re-pick）。
- `controller.reset(seed=0, keep_memory=True)`：保留上述规则 + lessons + skill memory；
- attempt 2：**`task_success=True`**（8 steps、3 replans、100.24s）；最终 VLM `verified=False`
  （假阴性；不改 task 结果）。总耗时 184.52s。
- 结果字段：**`failure_then_success=True`、`reflection_helped=True`、`success_on_attempt=2`**。
  attempt 2 的 plan 明确基于上一轮规则（重新定位 red marker 的双视角像素，不再连续小修正）。

### 3.2 stack：受限 budget 下首次尝试也通过

`artifacts/retry_matrix/pilot_stack_franka_retry8.json`（本地 fast-alignment 覆盖，`--retries 8`）：
**attempt 1 `task_success=True, verified=True`**，4 steps、1 replan、70.58s；两次双视角 pick
与对齐门均一次通过，无 re-pick。同一 stack 指令在早期默认参数/未限 budget 的 pilot 中
（`pilot_stack_franka.json`、`pilot_stack_think90.json`、`pilot_stack_think8192.json`）
失败：主因是对齐门 API 超时/thinking 空返回、释放互锁 veto、连续微调把方块抖落。因此
“stack 是否通过”强烈依赖对齐延迟和修正预算；**在可工作的配置下，stack 首次即通过**。

### 3.3 默认 thinking alignment 的 pilot（失败档案，保留可复现）

| 文件 | 配置 | 结果 |
|---|---|---|
| `artifacts/retry_matrix/pilot_stack_franka.json` | 默认 align thinking + 20s，`--retries 3` | 4/4 attempts fail；多轮 `alignment gate unavailable: read timed out`；reflection 仍产出 2 条/次，但重试被 API 超时拖住 |
| `pilot_stack_franka_fast.json` | align thinking=0，未限修正 budget，`--retries 2` | 3/3 fail；对齐门来回微调（±x/y 振荡）→ 互锁 veto/滑脱；失败反思产出规则 |
| `pilot_stack_think90.json` | thinking=1、timeout=90、`--retries 0` | 1 attempt 134s；第 1 次 gate 输出修正后移动 23.6mm，仍被 15mm 互锁 veto；第 2 次 gate thinking 空返回（finish_reason=length） |
| `pilot_stack_think8192.json` | thinking=1、timeout=90、max_tokens=8192 | 1 attempt 441.7s 仍失败；思考对齐太慢，不适合 50 次重试循环 |

结论：**默认 alignment thinking 20s 在本机不可用于长重试**；需要本地覆盖或提高
timeout/预算。`_robot_align_llm_settings()` 的默认值未改（测试仍断言 thinking 默认开、
20s 上限），文档明确区分默认与运行覆盖。

## 4. 组合矩阵（环境 × 机械臂）

### 4.1 兼容性矩阵（无 LLM/API；加载 + 三相机 + 标定）

- `artifacts/retry_matrix/compat_stack_arms/compat.json`：**stack × 全部 16 机械臂**
  → 首轮 15/16 `ok=True`，三路相机 `front/overhead/wrist` 均成功，标定可读；`so_100`
  一次 `glGenVertexArrays` OpenGL 错误；单独重试 `artifacts/retry_matrix/compat_stack_so100/compat.json`
  → `ok=True`（8.0s），即**重试后 16/16 组合可加载/取三路相机/标定**。
- `artifacts/retry_matrix/compat_all_arms/compat.json`：全矩阵扫描在 `reach × 16 臂`
  全部 16/16 `ok=True` 后中止（当时与真实重试 job 并发，单格约 15–27s；剩余 160 格
  ETA ~30–50min，本次未跑完）。**这不是 176 格全部通过**。
- 全部 11 环境的机械臂列表静态可得：16 臂 × 11 环境 = 176 组合；其中 6 个内置夹爪臂
  （`franka_with_gripper`、`gen3_lite`、`so_100`、`aloha_tactile`、`trossen_*`）自动用
  `builtin`，其余默认 `robotiq`。`retry_matrix_bench.py --compat-only --envs all
  --manipulators all` 可继续全量扫描（支持 `--resume`）。

### 4.2 真实 LLM 重试（本轮实际跑完的格子）

| env / arm | 重试预算 | attempts | task_success | verified | 结论 |
|---|---:|---:|---|---|---|
| pick_place / franka | 4 | 2 | **True**（attempt 2） | False | **失败→反思→成功；`reflection_helped=True`** |
| stack / franka | 8 | 1 | **True** | True | 本地 fast-alignment 覆盖下 attempt 1 通过（4 steps/70.58s） |
| stack / franka（早期默认/未限 budget） | 3/2/0/0 | 4/3/1/1 | False | False | 对齐超时/thinking 空返回/互锁 veto/连续微调抖落；见 §3.3 |
| stack / ur10 | 1（job 中止） | 1+ | False | False | attempt 1 规划校验失败：two-view pixels disagree 24px > 20px；之后 state 停滞，job 被手动停止，未得到有效结论 |

- 真实 11×16×重试全矩阵没有跑完：仅 `pick_place/franka`、`stack/franka`（及失败档案）
  是完整有效真实重试；`stack/ur10` 只到规划错误。**不能把矩阵写成全通过。**
- 可续跑命令：`python benchmarks/retry_matrix_bench.py --envs stack --manipulators all
  --retries 50`（每格独立、结果增量落盘、`--resume` 跳过已完成）；
  默认 `--retries 50` 是上限，成功即停。
- 为什么没跑全：单次 stack attempt 约 20–135s（thinking alignment 约 134–442s）；
  176 格即使每格 1 次也 >3h，50 次重试则是数量级更高。本轮优先把重试/反思机制、
  记忆跨 reset 保留和“失败后成功”的证据做扎实；全矩阵继续跑需要单独的长时预算。

## 5. 测试与限制

- `tests/test_retry_runner.py`：7 项单测（默认 50/校验、`verified` 不读仿真、重试预算、
  外部失败反思、失败反思→后续成功、`reflection_helped`、`keep_memory` reset、LLM playbook
  保留/修订/提速决策与 outcome ledger 解析、空间避让匹配与 402/停滞护栏）。
- `tests/test_session_retry.py`：2 项 UI 单测（失败自动重试→成功；`reset(keep_memory=True)`
  保留技能；UI“重置环境”后技能仍在；重试预算耗尽停止）。
- `tests/test_real_robot_input.py` 既有集成测试增加 `reset(keep_memory=True)` 保留规则断言。
- 全量收集 **414 项**；最近带覆盖率运行 **412 passed, 2 failed, 40 warnings in 476.68s**
  （2 failed 均为已知 OpenGL 清理 flake，分别单独重跑通过；全仓 79.65%，`agent/retry_runner.py`
  87%、`agent/orchestrator.py` 86%）。重试/空间记忆 7 项单测全通过。
- 拉取最新后额外修复：离线/oracle 路径未显式指定执行模式时恢复 learned expert，
  修复旧 `stack_place` 回归（真实多模态默认仍 `llm_ik`）。
- 完整 11×16×真实 API×50 重试在本机不可行（单 attempt 约 1–2 分钟，176 组合即使 1 次
  尝试也 >3 小时；50 次重试更久）；本文件如实区分 **compat 全矩阵**、**真实重试子集**与
  **默认 50 配置的 runner**。任何未实跑的格子不写成通过。

## 6. UI（AgentSession）的“重置环境”与自动重试（2026-12-25 追加）

### 6.1 为什么“第一次失败→重试成功；重置后再执行又失败”

截图对应的一次成功（`stack`，红色方块叠到蓝色方块上，`t=13.30s`）在**同一轮内部**完成了
`pick 失败 → feedback/replan 重试 → 最终成功`；轮末反思写入了 `pick` 精炼技能：
“open the gripper, re-ground the pick on the cube's current centre pixel in wrist+front views,
descend slightly lower before closing”。此前 UI 存在两个缺口：

1. 旧 `AgentSession._handle_reset()` 调用 `controller.reset()`（`keep_memory=False`），
   **清空** `lessons`、`skill_refinements`、`round_history`、`conversation`、`turn_count`，
   因此刚学到的 pick 规则在“重置环境”时被丢掉；
2. 之前的 `--retries` 默认 50 只接在 CLI/矩阵，**UI 的 AgentSession 没有任务级自动重试**，
   只依赖单轮内 `--max-replans 3` 的步骤修正。

所以重置后的“重新执行”从零开始，模型再次使用相近的错误 wrist 像素/初始抓取，耗尽步内
replan 后失败；成功轮学到的倾向不会自动带过去。

### 6.2 修复后的 UI 行为

- **“重置环境”默认保留学习记忆**：`AgentSession._handle_reset` 现在调用
  `controller.reset(keep_memory=True)`，状态栏会显示 `保留 N 条精炼技能记忆`；
  切换环境/缓存复用的场景重建仍用普通 reset（清空经验，避免跨环境污染）。
  需要彻底清空可设 `LLM_ROBOT_RESET_KEEP_MEMORY=0`。
- **UI 也自动重试**：每轮失败（VLM 最终校验失败 / `failed_reason` / abort，且非
  `task_success`）后，`AgentSession` 在 worker 线程里执行与 `run_with_retries` 等价的：
  `reset(keep_memory=True)` → 同一指令重新 `start`；日志打印
  `[retry] 第 x 次重试（上限 N）...保留 N 条技能记忆`，状态显示 `重试 x/y`；
  重试上限取 `LLM_ROBOT_MAX_RETRIES`（默认 **50**；设 0 可关闭）。
  成功时最终状态显示 `完成 ✓（重试 N 次后）`；预算耗尽显示
  `失败（已重试 N 次）` 并打印 `已达最大重试次数`。
  UI 里若仿真提供 `sim.task_success=True` 即停止重试（独立停止信号，**不进入 LLM 输入**）；
  真实硬件无该标志时以 VLM `verified_success` 为判据。
  `SessionSnapshot.retry_attempts` / `retry_max` 暴露当前重试计数。
- 重置后下一轮是连续的第 N+1 轮（`turn_count` 保留），plan prompt 的
  `Learned skill refinements` 会带上之前规则；如果仍失败，自动重试会继续带着记忆尝试。

**注意**：当前桌面上打开的旧 UI 进程是在改动前启动的，需要重启 `llm-robot demo`
（或重新 `uv run llm-robot demo`）才会加载新行为。`tests/test_session_retry.py` 用无网络
fake controller 验证：失败→自动重试→成功、`reset(keep_memory=True)` 保留 1 条 skill、
UI 重置后技能仍在、重试用尽后停止（2 项均通过）。

## 7. 收敛与速度：从硬编码冻结改为 LLM 自己决策（2026-12-25 第二次修正）

### 7.1 为什么上一版“PROVEN 冻结”更差，已撤回

第一版收敛修复把“成功后冻结成功配方、失败不覆盖、成本更小才替换”写成了确定性逻辑。实际跑出来更差：

- controller 按 `(steps, replans+对齐修正, sim_time)` 替 LLM 选了 PROVEN 配方，后续规划只给 PROVEN 规则和成功轮 review；
- 日志里第 2 轮起反复出现 `本轮未通过：保留 PROVEN 最优配方，失败探索规则不会覆盖它`；模型看不到失败轮刚学到的“连续 y 微调会滑脱、应换 overhead/front 或重新居中”等反思，只能一遍遍重放同一 pick/place 配方，接着在同样位置滑脱、修正、抖动失败；
- 失败不是证据不足，而是 LLM 的新观察被硬编码过滤掉了。**配方选择、收敛、何时提速是语义判断，不该由成本阈值或冻结策略替 LLM 决定。**

已删除 `proven_skills`、`best_success`、`_maybe_promote_success_recipe`、`_speed_cost`、`_plan_memory` 及配方过滤/PROVEN prompt；本地 `.env` 中收紧对齐预算的 `LLM_ROBOT_MAX_ALIGN_CORRECTIONS=2/RAISES=1` 覆盖也已移除（恢复代码默认 4/2）。安全层 `ReleaseInterlock` / workspace / 碰撞/时间保护仍是确定性硬约束，但**策略、学习、选配方、收敛和速度目标全部交给 LLM**。

### 7.2 现在：LLM-owned `playbook` + `outcome ledger`

每轮反思 JSON 新增必填 `playbook`，由 LLM 自己写：

```json
{"decision": "keep"|"revise"|"speed_optimize",
 "recipe": "<the approach to reuse or change>",
 "active_skills": [{"skill": "pick|place|...", "trigger": "...", "check": "...", "action": "..."}],
 "speed_goal": "<after success: fewer steps/replans/alignment corrections/simulation time>",
 "reason": "<why, citing the outcome ledger>"}
```

- `keep`：重用最近成功做法；`revise`：失败后换做法；`speed_optimize`：成功后保留有效做法并往更少步骤、更少重规划、更少对齐修正、更少仿真时间优化。
- `controller.playbook` **原样保存** LLM 的决策，不做成本比较、不做冻结、不自动替换。`reset(keep_memory=True)` / UI“重置环境”保留 playbook；普通 reset/切换环境清空。
- **outcome ledger**：最近 8 轮机器人可观测结果（`outcome`、`verified_success`、`steps`、`replans`、`alignment_checks`、`alignment_corrections`、`simulation_time_s`、`lesson`、`refined_action`）。不含目标坐标、仿真 target/task_success。
- 规划 prompt 同时携带：outcome ledger、上一轮 LLM playbook、所有最近 `skill_refinements`、历史 review；明确说明“这些是 LLM 自己的记录，供你判断如何收敛/提速”，不再写“PROVEN 必须先用”或“失败规则不可见”。prompt 要求：成功后优先复用有效做法并优化速度；失败后依据最新反思调整/切换；避免互相矛盾的修正。
- 反思 prompt 同时看到 outcome ledger、此前 playbook 和完整失败过程，因此 LLM 能判断“继续 keep 还是 revise”，而不是被 controller 强制选择。
- 日志：`[learn] LLM playbook 决策[speed_optimize] · 方案: ... · 速度目标: ... · 依据: ...`；下一轮 plan prompt 含 `YOUR LLM-AUTHORED PLAYBOOK` / `YOUR OUTCOME LEDGER`。
- 仍保留的安全边界：`ReleaseInterlock` 的夹持/对齐置信度/XY 误差/修正次数/抬升次数/行程/耗时是安全硬约束（防开爪、防无限循环）；它们不是策略选择，可配置但**不替代 LLM 决定用什么配方、何时改方案、何时提速**。

### 7.3 测试

- `test_retry_runner.py`：解析 LLM playbook（decision/recipe/active_skills/speed_goal/reason、非法 decision 丢弃）、`_outcome_ledger()` 与 `format_outcome_ledger()`；不再有 PROVEN 成本/冻结测试。
- `test_real_robot_input.py`：`test_every_round_reflects_and_refines_skill_even_on_success` 的 scripted reflection 带 playbook；断言 `controller.playbook` 保存、下一轮 plan 同时带 `YOUR LLM-AUTHORED PLAYBOOK` 与 `YOUR OUTCOME LEDGER`、`reset(keep_memory=True)` 保留 playbook；不再断言任何控制器硬选配方。
- 全量收集 414 项；最近带覆盖率运行与耗时见 [tests/README.md](../../tests/README.md) 和 `artifacts/logs/`。

### 7.4 空间记忆与重复失败/振荡护栏（2026-12-26）

用户 33 次 UI 重试日志显示：**只有文字规则、没有同场景空间锚点**，同一 `pick target_xyz`
被复用 20 轮，对齐方向在 wrist peek 的 ±y 间振荡，最后 DeepSeek HTTP 402 余额耗尽。

- 新增 LLM 自写的 **`spatial_memory`**（grasp/place/target/object 的 `target_xyz`、camera+pixel、
  confidence、evidence）：同 scene/seed 的 `keep_memory` 保留，换 seed 清空，**不导出/不跨构型迁移**；
  plan/reflect prompt 均可见，可按失败修订/降置信度。
- `avoid_actions`：只记录上一失败轮中**真正失败**的 pick/place/push/move 动作（target 4mm/
  relative 4mm/pixel 2.5px），下一轮 prompt 禁止复用，并进入 `plan_real` 的 3 次校验修复循环。
- 对齐 `correct`：优先用**实测几何 residual** 覆盖 LLM 视觉 delta；几何方向翻号直接 abort
  重规划（振荡断路器），不再链式 ±y nudge；align prompt 展示 `geometry_xy_error_mm`。
- 重试护栏：HTTP 402/Insufficient Balance **立即停止**；连续相同失败计划达到
  `LLM_ROBOT_MAX_STAGNANT_ATTEMPTS`（默认 4）停止（`run_with_retries` 与 UI `AgentSession` 均有）。
- 真实 API 探针 `spatial_probe9`（2 轮）：round1 成功后记录 red grasp `[0.4068,0.1722,0.0169]`、
  blue place `[0.6189,0.0995,0.0215]` 等 3 条；round2 读取并按失败更新（place 置信度 0.5 +
  overhead 顶面点），证明记录→注入→修订链路工作。
- 详细背景、修复和未验证项见 [SPATIAL_MEMORY_RETRY.md](SPATIAL_MEMORY_RETRY.md)。
