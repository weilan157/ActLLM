# ActLLM 架构说明（模块化重构版）

本文说明 2026-12 重构后的代码分层、线程模型、缓存策略、标准数据格式与兼容边界。
旧导入路径全部保留为薄门面，现有脚本与 84 个原始测试不需要改动。

## 1. 分层与目录

```
src/llm_robot/
├── core/                    # 无重依赖的基础层（常量、共享契约）
│   ├── constants.py         # POSITION_SCALE / VELOCITY_SCALE（模型与仿真共用）
│   ├── protocols.py         # RobotEnv / Policy / Planner / FrameSink 等结构化 Protocol
│   └── real_robot.py        # RobotObservation（图像+q/qd/gripper/TCP）+ 相机标定/反投影 + RobotGeometry
├── models/                  # 模型层：只处理数组/张量，不依赖 UI、Agent、仿真运行时
│   ├── action_expert.py     # FlowActionExpert + FlowActionExpert 训练/评估
│   ├── action_types.py      # ActionChunk
│   ├── tokenizer.py         # 离散动作 token（路径 1 基准）
│   ├── deepseek_client.py   # httpx DeepSeek Chat Completions 客户端
│   └── __init__.py          # 懒导出
├── agent/                   # Agent 层：规划、监督、执行、编排、后台会话
│   ├── schemas.py           # DemoPlanStep / DemoPlan / FeedbackDecision
│   ├── targets.py           # 目标名/颜色/中文名称解析
│   ├── policies.py          # beside offset、fixed-marker 防替换策略
│   ├── prompts.py           # System-2 规划 / 反馈 / 最终校验提示词
│   ├── real_prompts.py      # 真机多模态 prompt（图像 + q/qd/gripper/TCP；无 targets/task_success）
│   ├── real_parser.py       # camera+pixel → target_xyz（标定反投影 / workspace 校验）
│   ├── validation.py        # JSON 计划的技能白名单/限幅/工作空间校验
│   ├── parsers.py           # 三类 JSON 响应解析
│   ├── llm.py               # LLMStage：模型分层、client_factory、计时
│   ├── rule_planner.py      # 规则规划器（无网络 fallback）
│   ├── supervisor.py        # 逐步监督 + 最终校验（thinking 开关分层）
│   ├── deepseek_planner.py  # DexSuitePlanner 门面（plan/rule_plan/feedback/verify）
│   ├── executor.py          # ActionChunkRunner：技能 phase、动作块、限速、计时
│   ├── orchestrator.py      # DemoController：装配、多轮会话、状态反馈闭环
│   ├── retry_runner.py      # 任务级重试：失败→反思→保留记忆 reset→重试（默认 50 次）
│   ├── expert_cache.py      # 按机器人几何/训练配方缓存 demo 动作专家（组合层）
│   └── session.py           # AgentSession：后台线程命令/快照/控制器 LRU/IK 预热
├── simulation/              # 仿真层：只依赖 NumPy/各自后端
│   ├── planar_arm.py        # 3-DOF 平面 PD 臂 + 解析 IK（原 robot/sim_arm.py）
│   ├── synthesis.py         # PD rollout 合成训练数据（原在 flow_expert.py 中）
│   └── dexsuite/
│       ├── catalog.py       # 轻量静态机器人目录（不导入 torch）
│       ├── bootstrap.py     # torch.jit/dynamo 兼容、mimic URDF 补丁、目录缓存、Windows 控制台兼容
│       └── adapter.py       # DexSuiteSim / DexSuiteObservation / IK / 抓取状态 / camera_calibrations()
├── ui/                      # Qt 层：只消费快照、只发命令
│   ├── app.py               # run_demo / QApplication 入口
│   ├── window.py            # DemoWindow（布局、按钮、定时轮询、QPixmap 渲染）
│   ├── robot_cache.py       # 每个环境上次使用的机械臂/夹爪
│   ├── ime.py               # WSLg/Linux 输入法桥接检测
│   └── qt_utils.py          # 字体、相机帧 -> QPixmap
├── vision/                  # 纯 NumPy 视觉工具（不依赖 torch/Qt/仿真）
│   ├── video_compression.py # original 全帧基线 vs Astra 成对块 SSIM 视觉 token 压缩
│   └── visual_context.py    # real-robot 输入 A/B：original vs Astra 逐相机重建 + token/PSNR/PNG 账本
├── datasets/
│   └── lerobot/             # LeRobot v3.0 对齐的数据层（Parquet）
│       ├── schema.py        # info.json/features/DatasetSchema
│       ├── stats.py         # 统计量（min/max/mean/std/count）
│       ├── writer.py        # LeRobotDatasetWriter（真实 pandas+pyarrow Parquet）
│       ├── reader.py        # LeRobotDataset / Episode / 动作窗口 / delta_timestamps
│       ├── adapter.py       # canonical 观测-动作映射、gripper 编码、condition 还原
│       ├── export.py        # 合成 pairs -> v3 数据集
│       ├── recording.py     # Demo 轨迹（on_transition）-> v3 数据集
│       └── validate.py      # 元数据/索引/帧/统计量一致性校验
├── execution/               # 平面 100 Hz runtime + 技能（仍由 benchmarks/CLI 使用）
├── planning/                # 平面 stage-1 planner；deepseek_client 已迁到 models（旧路径为 shim）
├── benchmarks/              # 标准集、RDE 评测（测试/评测环境）
│   └── transfer_learning_bench.py # 多轮源学习→语义记忆→其他机械臂/夹爪迁移 A/B（速度/精度/轨迹）
├── cli.py                   # 唯一 CLI composition root（重依赖全部按命令懒加载）
└── demo/                    # 旧 demo 路径，逐一 re-export 新实现（不承载业务逻辑）
```

> `core/protocols.py` 只描述接口（`typing.Protocol`），用于说明可替换边界；当前
> `DexSuiteSim`、`ActionChunkRunner` 仍保留其专用方法以兼容测试，不强迫其继承 Protocol。

## 2. 依赖方向（禁止反向）

```
core.types/constants  <──────────────────────────────┐
      ▲                                               │
 models  ──> core                               datasets (numpy/pandas/pyarrow)
      ▲                                          ▲
 simulation ──> core                             │
      ▲                                          │
 agent (planner / executor / orchestrator / session) ──> models, simulation
      ▲                                          │
      └──────────── datasets.recording ──────────┘  (record-demo 组合层)
      ▲
 ui ──> agent.session + simulation.dexsuite.catalog + config（不导入 torch/Genesis/DexSuite）
      ▲
 cli / benchmarks（composition root，按命令懒加载）
```

- `ui/window.py` 不导入 PyTorch、DexSuite、Genesis、httpx，也不执行 `sim.step`/`capture_images`/`DemoController`。
- `models/action_expert.py` 不再导入 `SimArm`；训练数据生成已移到 `simulation/synthesis.py`。
- `simulation/**` 不导入 `agent`/`models`/`ui`/`demo`；只依赖 NumPy（DexSuite adapter 额外依赖 torch 做 IK）。
- 旧路径（`actions/*`、`planning/*`、`robot/*`、`demo/*`）只是 re-export 门面；新代码不依赖门面。
- `llm_robot.cli` 只在子命令函数内部懒加载重依赖，`llm-robot --help` 约 0.1 s。

架构守卫测试见 `tests/test_architecture.py`：子进程 import 断言、AST 依赖边界、旧/新对象同一性。
规划层另有 61 项测试（`tests/test_agent_modules.py`）锁定原符号、签名、prompt 逐字节一致性与依赖图。

## 3. UI 不再卡顿：后台 AgentSession

旧实现（基线）所有工作都在 Qt 主线程：

| 阻塞源 | 基线耗时 | 影响 |
|---|---:|---|
| 窗口构造（import dexsuite + 建场 + 专家 + 首渲染） | 21.76 s（启动到首帧 23.6 s） | 窗口几乎假死 |
| 环境切换重建场景 | 6.2–8.0 s / 次（切回已用过的也一样） | 下拉/切换冻结 |
| DeepSeek `plan` | 0.50–1.73 s（timeout 30 s×重试 → 最坏 90 s+） | 点击执行即冻结 |
| DeepSeek feedback / verify | 同客户端同步调用 | 每个技能/结束校验冻结 |
| 每个新场景首次 IK | 2.3–7.0 s | 第一次执行卡死 |
| 三路相机暖渲染 | 3.4–4.5 ms；首渲染 0.3 s | 叠加在 tick 中 |

新实现由 `agent/session.py::AgentSession` 独占一个后台线程，依次负责：

1. 懒导入 torch / dexsuite / 构建 DexSuite 场景（`DemoController` 只在此线程 import）。
2. 加载/训练动作专家（优先磁盘缓存）、预热 IK。
3. 执行 `controller.start()`（含同步 DeepSeek HTTP）与每一步 `controller.tick(1)`。
4. 在 worker 内完成 `capture_images()`（Genesis 的 GL 上下文自始至终属于同一线程）。
5. 以不可变 `SessionSnapshot` 发布状态；含 `state / status / plan_text / log_text /
   tcp / metrics / images / image_revision / busy / paused / available_* / gripper_map`。
6. `AgentSession` 不使用 Qt；也可用于无界面脚本/测试。

`ui/window.py` 仅：
- 构造静态控件（不查询 DexSuite；目录常量来自 `simulation/dexsuite/catalog.py`）。
- 用 33 ms `QTimer` 轮询 `snapshot().revision`；只有 revision 变化才刷新控件。
- 把 NumPy RGB 帧在 GUI 线程转 `QPixmap`（`ui/qt_utils.py`）。
- 通过 `session.run / load / reset / set_paused / close` 投递命令；按钮状态由快照驱动，避免重入。

### 验证数字（本机 Windows，RTX 3080 未用，RTX 3080 机器；torch 2.16 CPU，DexSuite 0.1.0）

- **窗口构造 + `show()`：0.031 s**（基线 21.76 s / 到首帧 23.6 s）。
- **加载期间事件循环最大间隔：约 0.60 s**（含首次导入时的 GIL 竞争；此前为 10 秒级无响应）。
- **点击执行到完成期间事件循环最大间隔：0.018 s**（`ui-session-smoke.log`）。
- **最终版在线冒烟**（`ui-session-smoke-online.log`，`--mode auto`）：构造 + `show()` 0.032 s；
  环境就绪 22.62 s；`deepseek-flash` 思考规划 3358 ms；点击到完成 5.58 s（含最终校验），
  期间事件循环最大间隔 **0.015 s**。
- 环境**首次**就绪约 20–25 s（上游 Genesis 建场/import 约 20 s + IK 预热约 2.4 s；没有虚报为更快）；
  期间窗口立即显示“后台加载…”并可移动、重绘、点关闭。
- **切回已加载过的环境：0.02 s**（缓存复用；基线 6.2–8.0 s）。复用后执行正常。
- IK 预热后首个执行 1 步 move：约 0.4 s wall（基线首个 tick 最大 2.43 s）。
- 专家缓存：命中 load 约 9 ms（基线每次 7↔6 DoF 切换重训 200 ms+；新进程首次训练约 1.6 s）。
- 动作专家推理约 0.08 ms/次，不是瓶颈；相机分辨率 64–224 像素暖渲染相近，因此不靠降分辨率。

### 控制器 LRU 缓存与内存

- `AgentSession` 以 `(env, manipulator, gripper, mode, model_path, camera_size, seed)` 为 key
  缓存已构建的 `DemoController`，默认最多保留 **2** 个非活动场景；命中时 `reset()` + 刷新相机，不重建。
- 设置 `LLM_ROBOT_CONTROLLER_CACHE_SIZE=0` 可关闭缓存（关闭后旧场景立即 `close`）。
- 每个场景约 0.4–1.3 GB RSS；缓存上限可调。淘汰/关闭时 `close()` + 丢引用 + `gc.collect()`。
- `AgentSession.close()` 先停循环，再在 worker 线程释放所有场景；UI 不直接操作 scene。
- 动作专家磁盘缓存位于 `~/.cache/llm_robot/experts/`（`LLM_ROBOT_EXPERT_CACHE` 可覆盖为目录），
  key 覆盖 joint_dim、关节限位、控制周期、网络超参、训练种子/步数；损坏缓存自动重训并原子替换。

### 仍存在的限制

- 首次冷加载的绝对时间瓶颈在上游：`import dexsuite`（torch/Genesis/Quadrants，约 5.7 s）+
  `gs.Scene.build`（约 8–9 s）+ 物理/IK 首次编译；不在本项目能安全消除的范围内。
  已将“待机等待”变为“可交互的后台加载”，并用缓存消除重复构建。
- **Genesis/Quadrants 的线程亲和性**：上游把 LLVM 初始化绑定到首次建场景的线程。桌面应用
  从进程启动就让 `AgentSession` worker 独占 DexSuite 生命周期（该路径已验证）。同一进程内
  如果先在其他线程/主线程建过场景，再把新的 `AgentSession` 指向 DexSuite，Quadrants 可能报
  `std::this_thread::get_id() == main_thread_id_`。集成测试因此用干净子进程复现真实启动路径；
  不要把同一进程的 DexSuite 主线程测试与 worker 集成混用。
- 真实窗口的点击/截图验证受本会话桌面控制授权限制；交互链路用同一 `DemoWindow` 的
  Qt 离屏冒烟日志验证（`artifacts/logs/ui-session-smoke.log`），并补充纯窗口单元测试。
- 退出时 Genesis 的 atexit 清理仍可能打印 OpenGL GLError（上游清理顺序问题）；退出码为 0。

## 4. 标准格式：LeRobotDataset v3.0 对齐

`src/llm_robot/datasets/lerobot/` 实现的是**真实 Parquet 的 LeRobot v3.0 子集**
（不含 image/video 特征；tabular state/action 数据可直接用于非视觉策略）。

### 目录与元数据

```
<dataset_root>/
├── meta/
│   ├── info.json                       # codebase_version="v3.0", fps, features, ...
│   ├── stats.json                      # 每特征 min/max/mean/std/count
│   ├── tasks.parquet                   # task 字符串为 index，task_index 列
│   └── episodes/chunk-000/file-000.parquet
└── data/chunk-000/file-000.parquet
```

- `features` 含 LeRobot 默认列 `timestamp / frame_index / episode_index / index / task_index`，
  以及 canonical（`D = arm_dof`）：
  - `observation.state`：`[q(D), qd(D), gripper.closedness]`，float32，shape `(2D+1,)`
  - `observation.q_target`：`[q_target(D)]` rad，float32，shape `(D,)`（可选，可关闭）
  - `action`：`[joint_target(D) rad, gripper.closedness]`，float32，shape `(D+1,)`，
    **绝对关节目标**（非 delta）；gripper 统一 0=open / 1=closed
- 状态 q / qd 单位 rad、rad/s；action 为控制目标，不是 100 Hz 插值中间命令；
  `fps = 20`（DexSuite 控制频率或 chunk 频率）。
- 每 episode 元数据含 `episode_index/tasks/length/data/chunk_index/data/file_index/
  dataset_from_index/dataset_to_index/meta/episodes/*` 及逐特征统计。
- 动作块按 LeRobot 原生的逐帧 `action` + `delta_timestamps` / `get_action_window` 还原，
  不把整块 flatten 进 action；避免跨 episode 取窗。合成 pair 的 `chunks` 可位精确还原。
- `validate_dataset` 校验元数据、列/形状、索引连续性、时间戳、字段范围、统计量可重算等；
  负例测试 23 项。写入依赖 `pandas>=2.3`、`pyarrow>=25`（已加入依赖并锁定在 `uv.lock`）。
- **未实现**：`observation.images.*` / MP4 视频分片、LeRobot Hub 下载/上传、与 LeRobot
  官方 `LeRobotDataset` 的运行时交叉校验（本机未安装 `lerobot`，字段按 v3.0 源码对齐并自测）。

### CLI

```powershell
# 合成 pairs -> LeRobot v3 数据集（D=3 reach，或 --generator joint --joint-dim 7）
.\.venv\Scripts\llm-robot.exe dataset export --out artifacts\lerobot_reach --generator reach --num-pairs 64 --overwrite
.\.venv\Scripts\llm-robot.exe dataset inspect artifacts\lerobot_reach
.\.venv\Scripts\llm-robot.exe dataset validate artifacts\lerobot_reach

# 运行一条真实 DexSuite 指令并记录轨迹（tabular state/action；本机已实测 12 帧、validate OK）
.\.venv\Scripts\llm-robot.exe record-demo --out artifacts\lerobot_reach_demo `
  --instruction "move to (0.40, 0.10, 0.35)" --env reach --manipulator franka --gripper robotiq --mode offline --overwrite
```

`export_pairs`（已有 47 项测试）支持 `reach`（3-DoF，`SimArm`）与 `joint`（任意 D，默认 7），
输出依次为 `observation.state`、`observation.q_target`、`action`；`load_pairs` / `get_action_window`
可还原训练输入。`record-demo` 通过 `ActionChunkRunner.on_transition` 的纯回调 seam 记录每个控制周期
的 pre-step 观测与 canonical command，不修改仿真/模型即可移植到其他机器人。

### 移植到 LeRobot

1. 依赖/环境：把本仓库 `datasets/lerobot` 写出的 `root` 作为 LeRobot 本地数据集目录；在安装了
   LeRobot v3 读取器的环境里直接读取（tabular 子集，不含视频）。
2. 策略侧：`observation.state`、`observation.q_target`、`action` 与 `info.json` 一致；
   接现有 `FlowActionExpert` 时用 `conditions_from_frame` 还原 `[q/2.6, qd/4.0, q_target/2.6]`
   （缩放只属于模型，不写入数据集）。
3. 若需要视觉/视频或上游 `LeRobotDataset` 的完整校验，后续安装 `lerobot` 后可直接用官方 reader
   做交叉验证；本轮未伪称已验证官方库。

## 5. 兼容门面（全部保留，禁止在门面加逻辑）

| 旧路径 | 新 canonical 模块 |
|---|---|
| `llm_robot.demo.planner` | `llm_robot.agent.{schemas,targets,policies,prompts,validation,parsers,rule_planner,llm,supervisor,deepseek_planner}` |
| `llm_robot.demo.controller` | `llm_robot.agent.orchestrator` |
| `llm_robot.demo.runner` | `llm_robot.agent.executor` |
| `llm_robot.demo.dexsuite_env` | `llm_robot.simulation.dexsuite.{catalog,bootstrap,adapter}` |
| `llm_robot.demo.app` | `llm_robot.ui.{app,window,ime,robot_cache,qt_utils}` |
| `llm_robot.actions.flow_expert` | `llm_robot.models.action_expert`（+ `simulation.synthesis` 的数据生成器） |
| `llm_robot.actions.types` / `tokenizer` | `llm_robot.models.action_types` / `tokenizer` |
| `llm_robot.planning.deepseek_client` | `llm_robot.models.deepseek_client` |
| `llm_robot.robot.sim_arm` | `llm_robot.simulation.planar_arm` |
| `llm_robot.demo` 包级 `__all__` | 懒加载重导出以上各层；`from llm_robot.demo import app` 仍可用 |

- `demo/planner.py` 保留原 50 个顶层名字（含 `_find_targets_in_order`、`_enforce_grasp_target`、
  `_validate_steps` 等私有函数）；`demo/runner.py` 保留 `_phase_plan`、`_SkillOutcome` 等。
- `actions`/`demo` 包 `__init__` 改为 PEP 562 懒导出：`from llm_robot.actions.types import ActionChunk`
  不再触发 torch 导入（1.75 s → 0.15 s）。
- 旧 `artifacts/flow_expert.pt` 等 checkpoint 格式不变，`FlowActionExpert.load` 继续可读。
- CLI 原有 7 个子命令及参数保持不变；只新增 `dataset`、`record-demo`。

## 6. 测试与验证

| 测试文件 | 覆盖 |
|---|---|
| `tests/test_core.py`（原有 83） | 规划、解析、流程、DexSuite 集成、规则/执行行为 |
| `tests/test_deepseek_e2e.py`（原有 1） | mock HTTP 端到端 |
| `tests/test_agent_modules.py`（61） | 规划层 shim 同一性、签名、prompt SHA、AST 边界、fake client |
| `tests/test_lerobot_dataset.py`（47） | v3 元数据、Parquet round-trip、stats、窗口、validate 负例、D=3/7 导出 |
| `tests/test_architecture.py` | 轻量 import 边界、依赖方向、facades、无 UI 重依赖 |
| `tests/test_recording.py` | `on_transition` → canonical 帧 → LeRobot 数据集 |
| `tests/test_session.py` | 后台命令/快照/暂停/重置/LRU 缓存（fake controller） |
| `tests/test_ui_window.py` | 在干净 Qt 子进程中跑 3 项窗口快照/按钮委托检查（fake session + offscreen） |
| `tests/test_session_integration.py` | 真实 DexSuite 在 worker 线程加载/执行/关闭（干净子进程） |
| `tests/test_cli_e2e.py` | 真实 `llm-robot.exe` 入口、外部读取产物、损坏数据非零退出 |
| `tests/test_ui_e2e.py` | 真实 `DemoWindow` + DexSuite 按钮执行与事件循环响应预算 |
| `tests/test_record_demo_e2e.py` | 真实 `record-demo` → LeRobot v3 → 独立重读/validate |
| `tests/test_live_deepseek.py` | 带密钥真实 DeepSeek `plan → feedback → verify`（缺 key 自动 skip） |
| `tests/test_performance.py` / `benchmarks/perf_gate.py` | 用户路径时间预算门禁与 JSON 报告 |
| `tests/test_snapshots.py` / `tests/snapshots/` | 规则规划 golden 期望输出 |
| `tests/test_robodojo_protocol.py`（20） | RoboDojo/XR Harness 42 任务协议、252/6300 排程、SR/Score 聚合、严格缺口审计 |
| `tests/test_video_compression.py`（18） | Astra 成对块 SSIM 视觉 token 压缩 vs original 全帧基线、重建质量与 CLI |
| `tests/test_real_robot_input.py`（28 unit + 2 integration） | 真机对齐多模态 LLM 输入：图像+q/qd/gripper/TCP→像素→标定反投影；两点三角化 move、push、对齐门慢微调/夹持守卫、反思记忆；真实 DexSuite 标定/controller 冒烟 |
| `tests/test_visual_context.py`（5 unit） | Astra 视觉上下文 A/B：original 不变、首帧 full/后续 delta 重建、aligned-block 丢失 vs offset-block 保留、多相机 token 统计 |
| `tests/test_retry_runner.py`（7 unit） | 任务级重试/记忆保留/外部失败反思、LLM playbook/outcome ledger、语义记忆导出导入、空间避让匹配与 402/停滞护栏 |
| `tests/test_session_retry.py`（2 unit） | UI 自动重试、重置环境保留技能/playbook |
| `tests/test_transfer_learning_metrics.py`（3 unit） | 迁移基准：几何堆叠成功/XY-Z误差、TCP路径/多余横移/反转/jerk、arm:gripper解析 |

运行：

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m pytest tests -q
```

当前共收集 **414** 个用例（2026-12-25 拉取最新后：此前 298 项 +
System-1 runtime/safety/action policies/motion policy/depth/RAP 新增 104 项 +
任务级重试/反思/空间记忆 7 项 + UI 重试/重置 2 项 + 迁移基准指标 3 项；原 84 项回归全部保留）。
最近带覆盖率全量 **412 passed, 2 failed in 476.68s**（2 个 OpenGL 清理 flake，单独重跑通过；见 [tests/README.md](../tests/README.md)）。
总行覆盖 **79.65%**
（13508 statements；`agent/retry_runner.py` 87%、`agent/orchestrator.py` 86%）。
XR Harness 测试
标准对照、已对齐项与剩余差距见 [XR_HARNESS_TEST_ALIGNMENT.md](XR_HARNESS_TEST_ALIGNMENT.md)；
RoboDojo 基准的严格完成情况与 15 项差距清单见 [ROBODOJO_ALIGNMENT.md](ROBODOJO_ALIGNMENT.md)；
视觉 token 压缩算法与实测见 [VIDEO_COMPRESSION.md](VIDEO_COMPRESSION.md)；
任务级重试 + 反思技能实测见 [RETRY_REFLECTION_BENCH.md](RETRY_REFLECTION_BENCH.md)；
分层命令见 [tests/README.md](../tests/README.md)。


## 7. 评审改进后的模块边界（2026-12-25）

评审指出三条主线需要补强：(1) 动作专家定位与关节轨迹拟合的边界；(2) 多模态数据与触觉/接触记录；(3) 仿真与真机后端的隔离，以及实验对照与可复现性。本轮按最小侵入原则补上接口与数据层，不删除既有研究基线。

| 新增/改动 | 位置 | 作用 |
|---|---|---|
| `RobotBackend` / `BackendCapabilities` / `ContactState` / `DummyRealRobotBackend` | `core/robot_backend.py` | 统一仿真/真机后端契约；显式声明是否有物体真值、支撑面、持物偏移、触觉/深度/抓取状态。`DummyRealRobotBackend` 提供硬件形状后端用于测试/干跑。 |
| `DexSuiteSim.capabilities` | `simulation/dexsuite/adapter.py` | 仿真后端声明自己的真值能力（`world_state_source="simulator_ground_truth"`, `has_support_surface=True` 等）。 |
| 能力位检查 | `agent/executor.py`（`_backend_capabilities`、`_release_tcp_target`、`_begin_step`、`_step_succeeded`） | 执行器不再无条件调用 `support_surface_z` / `held_object_offset` / `target_entity_aabb`；无真值后端使用校准平面高度、TCP 释放点与夹爪闭合度判据。 |
| `DemoController(backend=...)` / `AgentSession(backend_factory=...)` | `agent/orchestrator.py` / `agent/session.py` | 控制器与会话可注入非 DexSuite 后端（ROS 2 适配器 / 测试后端），并在创建专家时识别非仿真后端（不执行 DexSuite 合成数据生成）。 |
| `JointTrajectoryResidualExpert` / `TrajectoryExpertSpec` | `models/trajectory_expert.py` | 把现有的确定性残差 + rectified-flow 两路显式命名；`sample(..., stochastic=...)` 在 `metadata` 中记录 `expert` 与 `position_error_rad`。 |
| `PolicyRegistry` / `PolicySpec` / `default_policy_registry` | `models/policy_registry.py` | arm_trajectory / hand_manipulation / arm_policy 三类角色分开注册；每个策略声明观测键与动作维度。 |
| `HandObservation` / `HandAction` / `PinchGraspPolicy` / `hand_contact_summary` | `models/hand_policy.py` | 灵巧手独立观测（手指关节位置/速度、接触、触觉、物体位姿、抓持状态）与动作（关节目标、抓持力、接触模式、阶段）；提供先接触再保持的基线控制器，接触丢失会进入 `slipping`。 |
| `CameraModel` / `CameraManager` / `UnprojectionResult` | `perception/camera_manager.py` | 针孔相机模型；`unproject` 支持深度（含不确定性传播）、平面与纯射线三种来源；`CameraManager.ground_pixel` 按 depth → plane → ray 优先级落点。 |
| `point_cloud_from_depth` / `fuse_points` / `bounding_box_from_cloud` | `perception/depth_fusion.py` | 深度图反投影到基座坐标系，按体素融合多视角点云。 |
| `PoseSE3` / `ObjectState` | `perception/object_state.py` | SE(3) 位姿（位置 + 四元数）、尺寸、速度、可抓区域、置信度；提供 `from_matrix` / `to_matrix` / `aabb` / `to_dict`。 |
| `SceneGraph` / `SceneEdge` | `perception/scene_graph.py` | 对象间空间关系：`on_top_of`、`beside`、`left_of`/`right_of`、`in_front`/`behind`、`near`。 |
| `MultimodalDatasetStore` / `MultimodalEpisode` | `datasets/lerobot/multimodal.py` | 在标准 LeRobot v3 数据集旁增加 `multimodal/` side-car：相机帧 PNG、触觉/接触/物体姿态 `.npy`、`episode_XXXXX.json` 元数据（instruction / success / failure_reason / robot_config）与 `manifest.json`；`validate()` 检查帧文件、计数与数组文件。 |
| `TrajectoryRecorder(multimodal=...)` / `record_demo_episode(..., include_images=True)` | `datasets/lerobot/recording.py` | 录制时同步输出图像与多模态元数据；默认仍为纯 tabular。 |
| `ExperimentRecord` / `new_experiment` / `summarize_variants` / `compare_variants` / `chunk_consistency` | `benchmarks/experiments.py` | 可复现实验账本（机器人/环境/数据集/checkpoint/seed/任务/轨迹/指标/失败分析）与 variant 对照（Success Rate、平均延迟、chunk 连续性、恢复率、每任务成功率、失败原因直方图）。 |
| `ActionChunkRunner(max_residual_rad=...)` | `agent/executor.py` | 残差限幅可配置（默认仍为 `MAX_RESIDUAL_RAD=0.005` 的演示级保守值），便于策略评估时放宽。 |

### 依赖方向补充

- `perception/` 只依赖 NumPy，不导入 torch/Qt/DexSuite/agent；`models/` 新增模块仍遵守 model→core 单向。
- `core/robot_backend.py` 只依赖 NumPy 与 `core/real_robot`；`DummyRealRobotBackend.observe()` 返回已有的 `RobotObservation`。
- `datasets/lerobot/multimodal.py` 依赖 Pillow + NumPy（项目依赖内），不引入 LeRobot Hub / datasets。
- `benchmarks/experiments.py` 纯 Python/NumPy，可被 CLI/测试无重依赖导入。

### 仍未做的部分（避免把接口当成能力）

- 没有真实的 Sys-1 学习型操作策略（ACT / Diffusion / Flow 公平对照只提供了账本和指标聚合，训练与数据管道尚未跑齐）。
- ROS 2 后端只有契约与 `DummyRealRobotBackend`；真正的 `ros2_control` / MoveIt 2 / 手部驱动没有接入。
- 触觉数据只提供了存储与手部策略契约；仿真器本身目前不输出触觉阵列。
- `perception` 目前提供几何工具与对象状态结构，没有接入相机检测模型（VLM 仍用像素 + 标定落点）。

## 9. 三种 System-1 动作策略族（ACT / Diffusion Policy / Flow Matching）

`src/llm_robot/models/action_policies.py` 在同一个接口下实现三种绝对动作块策略
（与 `FlowActionExpert` 相同的 `sample(q, qd, q_target) -> ActionChunk`）：

| 策略 | 关键结构 | 训练目标 | 采样 |
|---|---|---|---|
| `ActPolicy` (ACT) | CVAE：编码器 `q(z\|chunk)` + 解码器 `chunk=Dec(cond,z)` | 重构 + KL | 单次前向 |
| `DiffusionPolicy` | DDPM 噪声预测网络（cosine noise level `tau`） | epsilon / v-pred | 确定性 DDIM |
| `FlowMatchingPolicy` | rectified-flow 速度场 | `v = x1-x0` | Euler 积分 |

同一合成数据集（`simulation/synthesis.generate_joint_dataset`）、同 seed、同训练
预算、留出集评估；基准脚本 `benchmarks/compare_action_policies.py` 输出
`artifacts/policy_comparison.json`，并附带仓库原有残差 `FlowActionExpert` 作为
参照。

实测（RTX 5060，7-DOF / 10×7 chunk，128 训练 / 32 留出样本，seed=0，6000 步；
「残差」指在关节空间插值基线上学习残差，与 `FlowActionExpert` 同构）：

| 策略 | 开环 MAE | 末行误差 | 推理 ms | 训练 s | 3-DOF 闭环 |
|---|---|---|---|---|---|
| Flow Matching（绝对） | 0.1333 rad | 0.1000 | 2.34 | 8.7 | 5/7 |
| Diffusion Policy（绝对） | 0.1387 rad | 0.1097 | 5.34 | 8.8 | 6/7 |
| ACT（绝对） | 0.2029 rad | 0.1914 | 0.24 | 15.2 | 7/7 |
| Flow Matching + 残差 | 0.1253 rad | 0.0929 | 2.22 | 8.3 | 7/7 |
| Diffusion + 残差 | 0.1211 rad | 0.0894 | 4.79 | 9.4 | 7/7 |
| ACT + 残差 | 0.1204 rad | 0.0830 | 0.26 | 14.6 | 7/7 |
| FlowActionExpert（残差基线） | 0.1639 rad | — | — | 31.0 | 7/7 |
| 插值基线（无学习） | 0.1181 rad | — | — | — | 7/7 |

多种子（seed 0/1/2）复测开环排序稳定：flow 0.135 < diffusion 0.152 < 残差基线 0.174 < act 0.186。
结论：同等容量与预算下 **Flow Matching** 是精度/延迟最均衡的选择；**Diffusion
Policy** 精度接近但推理最慢（10 步 DDIM）；**ACT** 推理最快但绝对模式欠拟合；三种
家族**加残差后都达到与残差基线同级的闭环成功率**，其中 ACT+残差 推理最快（0.26ms）、
Flow Matching+残差 综合最稳。

## 10. System-1 运动提议层与默认 LLM + IK（2026-12-25）

`src/llm_robot/motion_policy/` 把「谁提议动作块」从执行器中解耦出来，三套实现共用
`propose(q, qd, q_target) -> ActionChunk`：

| 模块 | 模式 | 说明 |
|---|---|---|
| `llm_motion_policy.LlmMotionPolicy` | `llm_ik`（默认） | LLM 提议相对位姿（`reference_frame: tcp` / `base`，单次 ≤2cm）；IK + 关节限位 + 限速插值；proposer 失败/缺失自动回退插值 |
| `expert_motion_policy.ExpertMotionPolicy` | `expert` | 包装 FlowActionExpert / ACT / Diffusion / Flow Matching |
| `hybrid_motion_policy.HybridMotionPolicy` | `hybrid` | LLM 目标做锚点，专家只加有界残差，终态仍钉在 LLM 目标上 |

- 执行器 `ActionChunkRunner(motion_policy=..., execution_mode=..., motion_proposer=...)`；
  `DemoController(execution_mode=...)` 默认 `llm_ik` 且**不训练专家**；
  `LLM_ROBOT_EXECUTION_MODE` / `--execution-mode` 可切换；显式传入 `expert` 时保持
  `expert` 模式。
- 提议接口：`agent/schemas.MotionProposal` + `agent/real_parser.parse_real_motion_response`
  + `agent/real_prompts.build_real_motion_messages`（`REAL_MOTION_SUFFIX`）+
  `DexSuitePlanner.propose_motion_real`。LLM 只在技能阶段边界被调用（事件驱动），
  不进入 100 Hz 循环；IK、限位、工作空间、释放仲裁都是确定性 System 0。
- 平面臂 `execution/runtime.RobotRuntime` 也接入同一 `MotionPolicy`（默认 `llm_ik`）。

### 深度图输出

- DexSuite `capture_images()` 渲染每个相机的 **metric depth**（z-buffer，米，
  float32 HxW），默认开启（`LLM_ROBOT_DEPTH_ENABLED=0` 关闭），`DexSuiteObservation.depth_images`；
  `observe(capture_images=True)` 会一并渲染。
- `RobotObservation.depth_images` 承载同一契约（`state_dict()["depth_cameras"]`），
  提示词状态行报告深度范围。
- `agent/depth_grounding.unproject_pixel_with_depth` 按 **z-buffer 深度**语义反投影
  （`z*K^-1[u,v,1]`，再变到基座帧）。
- **pick/place/push 的目标 XY 一律来自标定射线与 pick/place 平面的交点
  （`unproject_to_plane`），深度图不参与移动目标 XY**：深度反投影命中物体可见表面
  （方块顶面 z=0.05），把它当 z=0.025 的抓取点沿射线外移 1–3 cm，正是“抓空”的根因。
  单视角下像素每偏 5 px 约等于 7 cm 位置误差，所以提示词要求 **pick/place 尽量给出
  `camera2 + pixel2` 双视角**，控制器用双射线三角化（`CameraCalibration.triangulate`）
  精确恢复 3-D 中心（5 px 点击误差 → ~1 cm）；只在一个相机可见时才退回单视角平面解算。
- `LLM_ROBOT_DEPTH_ENABLED` 控制是否渲染深度图；无深度时同一路径退化到平面解算。

## 11. System-1 运行时模块（参照 XR-Harness 拆分，2026-12-25）

XR-Harness 把「机械臂执行力」和「任务编排 / 过程监督 / 经验复用」分开。ActLLM 的
`ActionChunkRunner` 原本把回放、成败判定、经验记录揉在一个约 2000 行的类里；现在的
`src/llm_robot/runtime/` 把三者拆成独立、纯 NumPy/data 的模块（不 import torch /
仿真器），由 `DemoController` 持有：

| 模块 | 角色 | 关键契约 |
|---|---|---|
| `runtime.capabilities` | **RAP 式能力发现**（System 0 边界） | `describe_backend(backend) -> RobotDescriptor`（设备树 arm/hand/camera/sensor + 能力 units/frame/constraint，含 `arm.limits` / `arm.workspace`）；`read_capability` / `write_capability` 按声明调用；不假定机器人型号（`arm.move_eef` 由 `solve_ik` 解）。后端也可自带 `describe()`（RAP 映射原样用；DexSuite 的旧式 introspection dict 会并入派生树，不会被误当空 descriptor）。 |
| `runtime.verifier` | **Watcher / SkillVerifier**（独立于控制器回执） | `verify_place(object_xyz, target_xyz, target_size_m, gripper, object_velocity_m_s, was_moved_after_retreat)` → `PlacementVerification`，成功条件 `object_on_target_support(3-D 高度, 非 2-D 像素) and object_is_stable and gripper_released`；`verify_pick(...)` 区分 PASS/FAIL/UNKNOWN；**只有证据能判成功，控制器“执行结束”不算**。 |
| `runtime.monitor` | **Monitor / SceneMonitor**（时间序列变化） | `observe(positions, gripper, holding, expected_holding)` → `MonitorEvent`（`OBJECT_MOVED`/`OBJECT_DISAPPEARED`/`OBJECT_APPEARED`/`GRIPPER_EMPTY_WHILE_HOLDING`/`HELD_OBJECT_SLIPPED`）；滑动基线 + 阈值，供 System 2 决定重观察/重抓/重规划。 |
| `runtime.scene_memory` | **Scene Memory**（结构化经验） | `SceneMemoryEntry`（task/object/target/camera/pixel_width/outcome/failure_type/recovery/device/calibration_version/object_size/occlusion/uncertainty/vision_agrees_physics）；`search(...)`、`recommend_camera(...)`（**guidance_only=True，只给相机提示，绝不给坐标**）、JSON 落盘。 |

`DemoController` 暴露：`describe_robot()` / `robot_capabilities()` /
`scene_memory_summary()` / `scene_monitor_summary()`，并持有 `skill_verifier` /
`scene_monitor` / `scene_memory` 实例。

**已接入主执行循环**（`orchestrator.py` + `executor.py`）：

RAP（Describe → Read/Write）：
- `ActionChunkRunner.__init__` 调 `describe_backend(sim)` 建 `runner.descriptor` /
  `runner.capability_names`；所有设备状态读取走 `runner.capability_read(...)`
  （`arm.state` / `arm.tcp` / `arm.limits` / `arm.workspace` / `hand.state`），
  IK 目标走 `runner.capability_write("arm.move_eef", {...})`（含 `q_init`）。
  未声明的 capability 直接 `KeyError`（不静默猜测、不假装成功）。
- 每个 tick 的关节指令经 `_check_joint_command` 对照声明的 `arm.limits` 校验：
  越界会记 warn 并裁剪，尺寸不符抛 `ValueError`（而非盲目 clip）。
- `DemoController.start` → `capability_audit()` 做一次 RAP Discover 审计，缺失执行器
  依赖的 capability 时记 warn；`describe_robot()` / `robot_capabilities()` 使用
  runner 的同一份 descriptor（`as_dict()` 含 `device_count`）。

Watcher / Monitor / Scene Memory：
- `_on_step_finish_real`：每个接触技能（pick/place）结束时调 `_watch_step`
  （Watcher 物理校验，verdict 写入 `feedback_history["watcher"]` 与 `state` 行）和
  `_monitor_scene`（Monitor 位移/滑脱事件，匿名化后写入 `feedback_history["monitor"]`
  ——**只暴露事件类型与幅度，绝不把 `cube_pos` 等仿真器 GT 名/坐标给 LLM**）。
- `_failure_process`：把本轮的 `watcher` / `monitor` 证据并入交给 LLM 的详细失败过程。
- `_align_check_real`：预放置悬停对齐阶段也调 `_monitor_scene(expected_holding=True)`，
  滑脱会作为证据交给对齐门 LLM。
- `_reflect_after_round` → `_remember_scene`：每轮收尾把 (task/object/target/outcome/
  failure_type/camera/round) 写入 `SceneMemory`，并出现在反思 review JSON 里。
- `_plan_from_real_inputs` → `_scene_memory_guidance`：把历史相机成功率作为
  `guidance_only=True` 的提示条目附在 `skill_refinements` 里传给规划 LLM（仅提示，
  不注入坐标）。

**边界纪律（沿用 XR-Harness）**：
- LLM 与 Watcher 都能参与判断，但**最终安全许可（是否开爪）仍由确定性 System 0
  的 `ReleaseInterlock` 掌握**（见 `safety/release_interlock.py`）。
- 历史经验只能作决策辅助，**不能替代当前现场证据**，也不能复用旧坐标/旧动作参数。
- Watcher 的成功判定要求 **3-D 支撑关系**，不能只看 2-D 像素中心（这正是「控制器回
  执成功但方块落在旁边」被误判的根源）。

**测试**：`tests/test_runtime_modules.py`（capability 发现/read/write、旧式 describe
并入、未声明 capability 拒绝、`write arm.move_eef` 透传 `q_init`/orientation、
place 3-D 支撑+释放校验、pick 空抓、monitor 位移/滑脱/消失、scene memory 检索与
JSON 往返、controller 运行时接口、**RAP 接线**：executor descriptor/read/write、
orchestrator `capability_audit`、关节指令超声明限位被拒绝）；`tests/test_architecture.py`
增加 `llm_robot.runtime*` 的轻量导入护栏（禁 torch/PySide6/dexsuite/genesis）。

### 11.1 对齐门决策层拆分（`runtime.alignment`，2026-12-25）

`ActionChunkRunner._run_alignment_gate` 原本一个 337 行方法干五件事：解析 LLM 回复、
几何/释放仲裁、预算判断、决定下一步、执行（插阶段/记日志）。过去几轮 bug（修正把
目标一起平移、几何差权威、几何振荡、waypoint 抖动）都出在 decision 与 execution
的耦合上。

现在拆为两层：

- **`runtime.alignment.evaluate_alignment(...) -> AlignmentOutcome`**（纯逻辑，无
  仿真/机器人）：输入模型的 `aligned/action/corrections/holding/confidence/evidence`
  + `GeometryAlignmentCheck` + `ReleaseInterlock.evaluate` + `AlignmentBudget`
  （修正/抬升/位移/耗时上限）+ 上次修正；输出 `action`（release/correct/raise/abort）、
  有界 `corrections`、`raise_dz`、`interlock`（完整 `ReleaseArbitration.as_dict()`）、
  `geometry_correction`、`oscillation_rejected`、`budget_exhausted`、`abort_reason`、
  日志行。含 `normalize_corrections`（裁剪 ±5cm、dz 强制 0）、
  `geometry_fallback_correction`（含**振荡守卫**：与上次修正点积为负则拒绝）。
- **executor `_run_alignment_gate`** 只做执行：调用 `evaluate_alignment` → 记录
  `alignment_history` → 打印日志 → 按 `outcome.action` 插入 `align_correct` /
  `align_raise` 阶段或 `_abort_step`。行为与拆分前逐项一致（22 个对齐门测试全过）。

边界：`runtime.alignment` 不 import torch/dexsuite（`test_architecture.py` 护栏），
可脱离模拟器单测；`tests/test_runtime_modules.py::TestAlignmentDecision` 覆盖
normalize / 几何 veto→abort / 几何兜底 / 振荡拒绝 / 预算耗尽。
