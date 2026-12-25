# 与 XR Harness 测试标准的对照与对齐记录

参考仓库：[X-Square-Robot/xr-harness](https://github.com/X-Square-Robot/xr-harness)，
本轮对照的固定快照为 `d3c8a87997ce61d383eea0598a5e6499f31431d8`（2026-12-24）。
ActLLM 是 Python + pytest + PySide6 + DexSuite 的单仓库机器人控制框架；XR Harness 是
TypeScript（XR Brain/Cerebellum）+ Python（RAP Runtime）的多组件栈。因此下面的“对齐”是
**测试原则、门禁机制与验收方法**的对齐，不照搬其工具链或规模。

主要对照材料：

- [xr-brain/docs/testing.md](https://github.com/X-Square-Robot/xr-harness/blob/main/xr-brain/docs/testing.md)
  （[中文版](https://github.com/X-Square-Robot/xr-harness/blob/main/xr-brain/docs/testing.zh.md)）— 测试策略
- [rap-runtime/docs/adapter-compatibility.md](https://github.com/X-Square-Robot/xr-harness/blob/main/rap-runtime/docs/adapter-compatibility.md)
  — RAP 适配器通用规范 / 执行与验收
- [rap-runtime/tests/acceptance/README.md](https://github.com/X-Square-Robot/xr-harness/blob/main/rap-runtime/tests/acceptance/README.md)
  — 跨机器人 Policy 验收
- [rap-runtime/tests/README.md](https://github.com/X-Square-Robot/xr-harness/blob/main/rap-runtime/tests/README.md)
  — 离线回归分层
- [docs/capability-constraints.md](https://github.com/X-Square-Robot/xr-harness/blob/main/docs/capability-constraints.md)
  — 能力限制审阅/验证

## 0. 结论摘要

**保留且本来就对齐的部分**：ActLLM 已有 84 项真实回归（含真实 DexSuite 物理抓取/放置、
固定标记不可抓、接触物理非瞬移、堵塞/失败终止、严格负例），在“测真实实现、测边界与错误路径、
不把成功标志当唯一证据”上已经接近 XR Harness 要求。

**本轮前的主要差距**：没有测试分层说明；没有带密钥真实 DeepSeek e2e；没有通过安装后的
真实 CLI/窗口入口的自动化 e2e；没有带预算的性能门禁；没有覆盖率门禁；没有 golden snapshot；
UI/worker 只有 fake 测试，真实窗口流程全靠手工日志；部分测试缺少资源隔离说明。

**该轮补齐后**：测试总数 **84 → 223**；新增 10 项真实路径/实时 API/性能/快照测试以及
`tests/README.md` 分层命令；加入性能预算（`benchmarks/perf_gate.py`）、覆盖率基线门禁
（80.19% 实测，回退门槛 70%）、真实 `llm-robot.exe` CLI e2e、真实 Qt 窗口 e2e、真实
`record-demo` e2e、带密钥 DeepSeek plan/feedback/verify e2e、以及黄金规划快照。
随后针对 RoboDojo / XR Harness 基准新增 20 项协议/审计测试，又新增 18 项视觉 token 压缩
测试、1 项架构边界测试、后续 30 项真机多模态输入测试、5 项视觉上下文 A/B 测试、6 项任务级
重试/反思测试、2 项 UI 重试/重置测试、3 项迁移指标测试，以及拉取最新的 runtime/safety/motion policy/depth/RAP 测试
（当前共 **413** 项），见
[ROBODOJO_ALIGNMENT.md](ROBODOJO_ALIGNMENT.md) 与 [VIDEO_COMPRESSION.md](VIDEO_COMPRESSION.md)。

**尚未完全对齐（已明确标注，不冒充达标）**：

1. XR Harness 对 `packages/*/*/src` 要求**每文件 100% 行覆盖率**；ActLLM 当前为全仓
   **80.19%** 的基线门禁，且 CLI/UI 大量代码在子进程中运行，coverage 统计不到，实际会更高但
   不能声称达到 per-file 100%。
2. 没有 GitHub Actions 等托管 CI；目前是本地分层命令 + JSON/日志证据。
3. Snapshot 只到“确定性规则计划 golden + prompt SHA”；没有 XR Brain 那种录制会话
   transcript replay、Web/ARIA/浏览器快照。
4. 真实入口是 `.venv` 中安装的 console script；未在干净环境安装 wheel 后验证构建产物。
5. 机器人验收只覆盖 DexSuite 单仿真族 + 平面臂，没有 RAP 的 6 后端矩阵、标定双臂 1 mm /
   0.02 rad 验收，也不涉及真机；不能把仿真通过率外推为真机成功率。

## 1. XR Harness 的测试标准（从仓库中抽取）

### 1.1 测试分层

| 层 | XR Harness 的做法 | 关键规则 |
|---|---|---|
| Unit | `pnpm run test`（vitest，包内 `tests/**`） | 边界、错误路径、事件顺序、竞态、契约回归；注册表要有 HMR 安全清理测试 |
| Coverage gate | `pnpm run test:coverage` | `packages/*/*/src` **每文件 100%**；未覆盖常是死代码；行覆盖 ≠ 功能正确 |
| Real-API e2e | `pnpm run test:e2e` | 带真实 key；缺 key 自动 skip；不吝惜真实推理；覆盖文件写入、多轮、工具、取消；最高价值是 shipped profile smoke |
| Expected output | `pnpm run test:expected` | 无 key 的 CLI/进程期望输出；`tests/expected/`；CI 跑构建产物 |
| Performance | `pnpm run test:bench`（必需 PR gate） | 用户路径；合成输入；时间/堆/扩展性预算；计时在纯 Node 下执行 |
| Snapshot | `pnpm run test:snapshot` | 录制会话最高 generation 回放；验证持久化结果；record/refresh 需评审 |
| Web snapshot | `pnpm run test:web` | Chromium/WebKit 对比；read-only replay；不允许自动 refresh |

### 1.2 执行与证据规则

1. **进程隔离不充分**：只隔离进程，不自动隔离端口、路径、子进程；每个测试自己持有并在
   teardown 释放资源；只能单独通过的 spec 是测试缺陷。
2. **优先真实实现，只 mock 昂贵/不确定边界**：LLM 适配器、网络、时钟可 mock；下游循环、工具、
   持久化、Loader 保持真实。
3. **验证外部世界，而不是自我报告**：重跑命令/外部重读文件；对 agent 输出做关键词探测不算
   e2e；对未修改文件断言字节一致；e2e 资源在 `afterEach` 释放。
4. **测试真实入口路径**：从已发布产物（`bin`/`lib`）启动，证据包括模型可见请求、持久化状态或
   用户可见输出；缺失配置要断言非零退出；测试专用组合不等于真实入口。
5. **单元测试走源码，构建产物另走 built smoke**。
6. **非平凡模型/协议/人类可见改动必须带无密钥录制场景**（当前 ActLLM 用 golden/expected 近似）。

### 1.3 机器人验收标准（RAP / acceptance）

- 同一 Policy 跨真实 RAP v3 服务/客户端/适配器运行；只有完全一致的 action/feedback 链路；
  本地替身只模拟驱动反馈，不推算真机成功率。
- 测**物理效果**而非回执：动作后重新 Read 位姿并比较误差；示例验收容差 **1 mm 三维位置 /
  0.02 rad 姿态**；单臂往返时另一臂必须保持。
- **负向控制必须失败**：反向、横向漂移、工具旋转漂移、另一臂误动；静态反馈不得通过到达
  验收；滑脱时运动验收通过但任务验收必须失败。
- 任务评分单独读取（`include_score`），检查 episode identity、评分有效性、初始未解决、
  结束后解决；不能把 `succeeded` 回执当作任务成功。
- 运动限制必须能追溯到当前设备/仿真契约（版本、单位、轴、周期、失败行为）；不得从示例推导
  或暗中截断/限速/插点；测试首点、替换窗、越界、取消、断联；真机默认只读、写操作需明确授权。
- Capability/limits 审阅：区分默认值、用户设置、硬约束；禁止静默截断；溢出必须可定位；
  “数据缺失”不能冒充成功。

## 2. ActLLM 对照矩阵

| 标准 | XR Harness | ActLLM（本轮前） | 本轮对齐后 | 状态 |
|---|---|---|---|---|
| 单元覆盖 | vitest 单元测试，紧邻代码 | 84 项 pytest，外加规划/数据/架构 130+；错误/边界丰富 | 保留；新增分层 `tests/README.md`、markers | ✅ 已对齐原则 |
| 覆盖率门禁 | per-file 100% | 无覆盖统计 | `pytest-cov`；全量实测 **80.19%**（413 项：RoboDojo 20 + 视觉压缩 18 + 真机多模态 30 + 视觉上下文 A/B 5 + 任务重试 6 + UI 重试 2 + 迁移指标 3 + 新 runtime/safety 等）；`fail_under=70` 基线；文档明确缺口 | ⚠️ 部分（基线，不是 100%） |
| 真实 API e2e | 带 key，缺 key skip；真实 DeepSeek | 只有 mock HTTP（`test_deepseek_e2e.py`）；真实 API 仅手工跑过 `test-api`/UI | 新增 `tests/test_live_deepseek.py`：真实连通性 + 真实 DeepSeek `plan → feedback → verify`；2 passed（约 3.6 s） | ✅ 已对齐 |
| 真实入口 e2e | 从 built `bin`/`lib` 启动，断言外部世界 | 手工 CLI/UI smoke；自动化只测类/函数 | 新增 `test_cli_e2e.py`（真实 `llm-robot.exe`：help / dataset export+inspect+validate / 损坏数据非零 / run）、`test_ui_e2e.py`（真实按钮→执行）、`test_record_demo_e2e.py` | ✅ 基本对齐；未验证 wheel built artifact |
| 验证外部世界 | 重读文件、负向控制、未改文件字节一致 | dataset validate 负例 23 项、物理验收多种（见 §3） | CLI e2e 独立读 Parquet/JSON；损坏 stats 必须非零；record e2e 重读帧并断言动作变化/时间戳；golden snapshot | ✅ 已对齐 |
| 只 mock 昂贵边界 | 保留真实 pipeline | 规划/会话/UI 有 fakes；真实 DexSuite 集成另有覆盖 | 保留 fake 单测；补真实 `AgentSession`、真实 `DemoWindow`、真实 CLI 录制；mock 不再是唯一证据 | ✅ 已对齐 |
| 资源隔离/teardown | 每例自持资源；只隔离进程不够；Teardown 必释放 | 本轮发现：Qt 与 Genesis 同进程混跑会在 teardown 触发原生崩溃；Genesis 首次建场绑定线程 | 所有 Qt/Genesis 真路径 e2e 用**干净子进程**；临时目录自动清理；session 关闭/控制器释放；文档解释线程/进程亲和性 | ✅ 已补齐（有实证） |
| 性能预算门禁 | 必需 PR gate；时间/堆/扩展预算 | 只有一次性手工测量 | `benchmarks/perf_gate.py` + `test_performance.py`；6 项毫秒预算，JSON 输出；实测全部 PASS | ✅ 部分对齐（未做堆/扩展预算） |
| 快照/期望输出 | 录制会话回放 + Web/ARIA 快照 | prompt SHA-256 测试 | 新增 `tests/snapshots/rule_plans.json` + `test_snapshots.py`（5 个确定性计划）；prompt SHA 保留 | ⚠️ 部分（无会话 replay/浏览器快照） |
| 能力/限制溯源 | 每个硬限制记录来源、版本、单位、失败行为 | 关节/工作空间来自 DexSuite 实例；规划/安全阈值部分为代码常量 | **RAP Describe/Read/Write 已接入执行器**：`describe_backend` 产出设备树（含 `arm.limits`/`arm.workspace` 声明约束），`capability_read`/`capability_write` 覆盖状态/IK/限位，越界关节指令会被拒绝并记 warn（不静默截断）；`capability_audit` 在每轮起点审计缺失能力；规划/安全阈值仍为代码常量（未追溯） | ⚠️ 部分对齐（capability 接线完成；阈值溯源仍待补齐） |
| 机器人验收 | 6 后端、1 mm/0.02 rad、双臂/另一臂保持、静态反馈/滑脱负例、真机 | 单 DexSuite 族；已有对象位置/高度/接触/堵塞/固定标记/重复失败等真实验收；无多后端矩阵、无 1mm 门槛、无真机 | 保留原有真实物理验收并整理映射（§3）；无新增硬件/多后端 | ⚠️ 原则对齐，规模/精度标准不照搬 |
| CI | GitHub Actions 必需门禁 | 无 CI 配置 | 本地分层命令 + JSON/日志；未接托管 CI | ❌ 未对齐（延期） |

## 3. ActLLM 已有的“验证世界”资产（XR 验收映射）

原始 `tests/test_core.py` 的真实 DexSuite 集成用例已经符合 XR Harness 的“Physical effect,
not receipt”思路：

| ActLLM 用例 | XR Harness 对应原则 |
|---|---|
| `test_pick_place_runs_and_moves_the_cube` | 动作后独立读 `cube_pos`/`goal_pos` 距离（<0.08 m）且 `task_success`；类似 RAP 的“运动验收 + 任务评分分离” |
| `test_grasp_uses_strict_contact_physics` | 禁止把物体吸附到 TCP；未接触时闭合夹爪不得移动方块（负向控制） |
| `test_pick_on_fixed_marker_aborts_with_feedback` | 不可执行目标必须拒绝，不能用其它物体替代（能力/边界约束） |
| `test_pick_plan_accounts_for_hand_geometry` | 执行前用真实 AABB/手型几何约束首点与抓取深度，防止手指插入桌面；类似“首点/边界”验收 |
| `test_stack_place_rests_on_support_instead_of_dropping` | 读最终物体高度验证落点，不信任“place succeeded” |
| `test_blocked_move_aborts_instead_of_hanging` | 卡死/超时保护必须终止，不能空转（失败行为可观察） |
| `test_repeated_pick_failure_aborts_instead_of_thrashing` | 连续失败且物体被推移 → 停止重试；不是无限重规划 |
| `test_final_place_beside_goal_is_not_rejudged_as_failure` | 状态验证优先于模型主观否定（控制权/判定职责边界） |
| `test_ability_hand_does_not_fling_scene_objects` | 真实物理稳定性回归（URDF mimic 补丁） |
| `validate_dataset` 负例（LeRobot） | 独立重读、每类损坏必须失败，含 23 个定向负例；类似“数据缺失不能冒充成功” |

**与 RAP 验收的差距**：ActLLM 没有跨适配器/多机器人相同 Policy 矩阵，也没有“1 mm / 0.02 rad”
这种统一标定门槛；数值阈值按任务/环境出现在代码中。我们的 DexSuite 仿真不会产生真机
成功率结论，报告里也不会这样声称。

## 4. 本轮新增的具体资产

| 文件 | 对齐目标 | 实测 |
|---|---|---|
| `tests/test_live_deepseek.py` | with-key 真实 API e2e，缺 key 自动 skip | 2 passed / 3.55 s（真实 DeepSeek，`deepseek-flash`） |
| `tests/test_cli_e2e.py` | 真实 console script 入口；外部重读产物；负例非零退出 | 3 passed / 6.81 s |
| `tests/test_ui_e2e.py` | 真实 Qt 窗口 + worker + DexSuite 按钮执行；事件循环不冻结 | 1 passed / 24.68 s；构造 <3 s，运行期最大间隔 <0.5 s |
| `tests/test_record_demo_e2e.py` | 真实 `record-demo` CLI → LeRobot 数据集 → 独立重读/validate | 1 passed / 23.20 s |
| `tests/test_performance.py` + `benchmarks/perf_gate.py` | 用户路径性能预算，JSON 报告，非零失败 | 1 passed；6 项全 PASS（见下表） |
| `tests/test_snapshots.py` + `tests/snapshots/rule_plans.json` | 确定性人工可见输出 golden；防回归 | 2 passed；5 个场景 |
| `tests/README.md` | 与 XR `tests/README.md` 对应的分层说明、命令、隔离规则 | — |
| `pyproject.toml` | markers、coverage baseline、`pytest-cov` dev 依赖 | `uv lock --check` 通过 |
| 测试隔离改造 | 避免 Qt/Genesis 同进程 teardown 崩溃；真实路径用干净进程 | 全量收集 413 项；412 passed / 1 个 OpenGL flake（单独重跑通过） |

### 性能门禁实测（本机 Windows，RTX 3080 未用，DexSuite CPU）

| 指标 | 实测 | 预算 |
|---|---:|---:|
| `llm_robot.agent` 冷导入（不得加载 torch / Qt） | 253 ms | 2500 ms |
| `llm-robot --help`（真实 console script） | 123 ms | 4000 ms |
| `DemoWindow` 构造 + show（fake session 隔离 UI） | 22 ms | 1500 ms |
| 动作专家缓存命中 | 8.5 ms | 750 ms |
| 专家 100 次 sample 平均 | 0.042 ms | 15 ms |
| 导出 16 对 LeRobot 数据 + validate | 118 ms | 20000 ms |

性能预算取观测值约 5–20 倍，目的是抓“导入重依赖、缓存失效、主线程建场”等架构回退；
另 `tests/test_ui_e2e.py` 额外断言真实运行期间事件循环最大间隔 < 0.5 s，记录在线
DeepSeek 场景为 15 ms（手工冒烟，见 `artifacts/logs/ui-session-smoke-online.log`）。

### 覆盖率基线（不是 100% 达标声明）

全量 `pytest --cov=llm_robot` 结果：**412 passed, 1 failed，80.19%**（12966 statements，
2568 missing；`benchmarks/robodojo.py`、`vision/video_compression.py` 均 91%，
`vision/visual_context.py` 97%，`core/real_robot.py` 90%、`agent/real_prompts.py` 94%、
`agent/orchestrator.py` 86%、`agent/retry_runner.py` 87%）。1 个 failed 为
Genesis/OpenGL 清理 flake（`glBindFramebuffer`），单独重跑 1 passed；耗时 6:56。
`cli.py`、`ui/window.py` 显示偏低（48%/9%），因为真实入口 e2e 在子进程中执行而 coverage
未追踪子进程；因此 80.19% 是保守下界。已设置 `--cov-fail-under=70` / `[tool.coverage.report]
fail_under=70` 作为防回退基线；与 XR Harness 的 per-file 100% 仍差一档，明确列为缺口。

## 5. 全量验证与命令

```powershell
cd C:\Users\20311\Desktop\actllm
$env:PYTHONUTF8 = '1'

# 全量（含真实 DexSuite；本机有 key，所以 live_api 2 项也运行）
.\.venv\Scripts\python.exe -m pytest tests -q

# 覆盖率基线门禁（约 6 分钟）
.\.venv\Scripts\python.exe -m pytest tests -q --cov=llm_robot `
  --cov-report=term-missing --cov-report=html:artifacts/coverage/html --cov-fail-under=70

# 性能门禁（独立运行，输出 JSON）
.\.venv\Scripts\python.exe benchmarks\perf_gate.py

# 仅真实 API；无 key 自动 skip
.\.venv\Scripts\python.exe -m pytest tests\test_live_deepseek.py -q
```

当前实测：**413 项收集；412 passed, 1 failed, 40 warnings in 400.43s**（有 key、覆盖率开启；
1 个 failed 为 OpenGL 清理 flake，单独重跑通过）；最新完整日志
`artifacts/logs/pytest-transfer-final.log`；
覆盖率 HTML/JSON：`artifacts/coverage/`。

## 6. 尚未对齐与建议优先级

1. **覆盖率**：先给 coverage 配置 `subprocess`/并行采集（或把真实入口 e2e 的调用改为
   coverage 包装），再逐文件补缺口到 100%；优先 `agent/session.py`、`datasets/lerobot/recording.py`、
   `agent/expert_cache.py`、`agent/targets.py`、`agent/validation.py`。
2. **CI**：把 §5 中的快速层、带 key 层（secret 控制，缺 key skip）、性能 gate 接入 GitHub
   Actions；Windows runner 跑 DexSuite/UI 集成，Linux runner 跑纯 Python 层。
3. **快照**：如果后续接入 UI/LLM 录制，采用 xr-harness 的 `snapshots/` + highest-generation
   replay 约定；当前 golden 仅是规则规划输出与 prompt digest。
4. **机器人验收**：若接入真实适配器/多机型，复用 RAP 的“同 policy 跨后端 + 物理位移/姿态
   容差 + 负向控制 + 任务评分独立读取 + 真机只读默认”；不要把单仿真阈值当作真机标准。
5. **限制溯源**：为 `MAX_COMMAND_RATE_RAD_S=4.0`、`MAX_RESIDUAL_RAD=0.005`、`MAX_PLAN_STEPS=10`、
   `IK_MAX_POS_ERROR=0.05` 等写明来源（项目策略/安全约束/厂商契约）、单位与适用范围；
   关节限位/工作空间已由 DexSuite 实例读取，可继续按 xr-harness 规则避免推导/静默截断。
6. **Built artifact**：增加 `uv build` 后在干净虚拟环境安装 wheel 并运行 console script 的 smoke；
   当前测试使用 `.venv\Scripts\llm-robot.exe`（editable 安装），不能替代 built artifact 验证。

---

**一句话结论**：ActLLM 在“真实实现 + 物理世界验证 + 负向控制”上原本基础较好；本轮补齐了
xr-harness 最关键的 with-key e2e、真实入口 e2e、性能预算门禁、覆盖率基线与 golden 期望，
并修正了 Qt/Genesis 同进程测试隔离缺陷；尚未对齐的是 per-file 100% 覆盖、托管 CI、
录制会话/浏览器快照与多机器人/真机验收规模。以上差距均已显式记录，不宣称全量达标。
