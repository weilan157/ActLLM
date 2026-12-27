# DeepSeek + 动作块（Action Chunk）机械臂控制框架

面向"DeepSeek 规划 + 连续高频控制"的工程化实现：**System-2（DeepSeek）只做技能级规划**，**System-1（动作专家）生成连续动作块**，**执行运行时以 100 Hz 插值执行并异步预取**。仿真环境可选 **DexSuite**。

> **2026-12 模块化重构**：代码已按 `ui / agent / models / simulation / datasets / perception` 分层，UI 通过后台 `AgentSession` 消费快照，不再在主线程建场、规划、步进或渲染；新增 LeRobot v3.0 对齐的 Parquet 数据集、多模态 side-car 与录制 CLI。原有 `demo/*`、`actions/*` 等导入路径保留为兼容门面，旧脚本与测试无需修改。完整设计、性能数据与迁移表见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。
>
> **评审改进（2026-12-25）**：① `core/robot_backend.py` 定义 `RobotBackend` / `BackendCapabilities` / `ContactState`，执行器用能力位而非直接探测 DexSuite 方法：无仿真真值的后端（`DummyRealRobotBackend`、未来 ROS 2 适配器）自动走校准平面高度与 gripper 状态判据；`DemoController(backend=...)` 与 `AgentSession(backend_factory=...)` 可替换仿真后端，`DexSuiteSim.capabilities` 显式声明其真值能力；② `models/trajectory_expert.py` 把现有专家显式命名为 `JointTrajectoryResidualExpert` 并区分 deterministic/flow 两路，`models/policy_registry.py` 管理 arm/hand 策略角色，`models/hand_policy.py` 为灵巧手提供独立观测/动作契约与捏持基线策略；③ `perception/` 新增相机深度反投影与不确定性、点云融合、SE(3) `ObjectState`、场景图；④ `datasets/lerobot/multimodal.py` 提供相机帧 PNG + 触觉/接触/物体姿态数组 + 指令/成功/失败原因的 side-car 录制（`record_demo_episode(..., include_images=True)`），标准 Parquet 仍过 `validate_dataset`；⑤ `benchmarks/experiments.py` 提供可复现实验账本（机器人/环境/数据集/checkpoint/seed/任务/轨迹/指标/失败分析）与 Success Rate / 延迟 / chunk 连续性 / 每任务成功率的 variant 对照表；⑥ `ActionChunkRunner(max_residual_rad=...)` 可配置残差上限，不再硬编码为演示级保守值。

## 模块化结构与性能要点

| 层 | 目录 | 职责 |
|---|---|---|
| UI | `ui/` | 仅 PySide6 窗口 / 轮询 `SessionSnapshot` / QPixmap；不含 torch、DexSuite 或 HTTP |
| Agent | `agent/` | 规划提示词/解析/规则/DeepSeek 监督、`ActionChunkRunner`、`DemoController`、专家缓存、后台 `AgentSession` |
| 模型 | `models/` | `FlowActionExpert`（`JointTrajectoryResidualExpert` 显式命名 + 策略注册表）、`HandPolicy` 契约/捏持基线策略、动作 tokenizer、DeepSeek 客户端（不依赖仿真/UI） |
| 感知 | `perception/` | 相机模型 + 深度反投影/不确定性、点云融合、SE(3) 物体状态、空间场景图（纯 NumPy） |
| 仿真 | `simulation/` | 平面臂、合成数据生成、DexSuite bootstrap（torch/URDF 兼容）与 adapter |
| 数据 | `datasets/lerobot/` | LeRobot v3.0 目录/元数据/Parquet 写入读取、统计校验、合成与真实 Demo 录制 |
| 评测 | `benchmarks/` | 标准测试集、RDE 适配、可复现实验账本与 variant 对照；`tests/` 为回归与边界守卫 |

- **界面卡顿**：窗口构造/显示从基线 **21.76 s → 0.031 s**；加载、DeepSeek 规划/反馈、IK/相机/物理全部在后台 `AgentSession` 线程；点击执行期间 Qt 事件循环最大间隔约 **18 ms**（基线会冻结 0.5–1.7 s 甚至更久）。加载期间窗口可拖动、重绘和关闭。
- **加载**：切回已加载环境 **0.02 s**（基线 6.2–8.0 s，控制器 LRU 默认保留 2 个场景）；首次 IK 在后台预热（基线首次执行卡 2.3–7.0 s，预热后首个 move 约 0.4 s）；动作专家缓存 load ≈ 9 ms。窗口只使用静态机器人目录，不再为建下拉框导入 dexsuite。**首次冷场景就绪仍需约 20–25 s**，受上游 Genesis 建场/import 限制；UI 不再被其冻结。
- **标准格式**：`llm-robot dataset export` 可从合成 pairs 生成真实 Parquet 的 LeRobot v3.0 数据集；`record-demo` 可运行一条 DexSuite 指令并记录轨迹（本机实测 12 帧、`validate` 通过）；`dataset inspect / validate` 可检查元数据、索引、统计和负例。当前为 tabular 子集（`observation.state` / `observation.q_target` / `action`），不含图像/视频。
- **测试标准**：已对照 [X-Square-Robot/xr-harness](https://github.com/X-Square-Robot/xr-harness) 补齐带密钥真实 DeepSeek e2e、真实 CLI/窗口/录制入口 e2e、性能预算门禁、覆盖率基线（79.62% 实测，70% 回退门槛）、golden 快照与干净子进程隔离；测试总数 **414**（最近全量 414 passed / 3 个 OpenGL 清理 flake，单独重跑通过，见 [tests/README.md](tests/README.md)），详见 [docs/XR_HARNESS_TEST_ALIGNMENT.md](docs/XR_HARNESS_TEST_ALIGNMENT.md) 与 [tests/README.md](tests/README.md)。
- **RoboDojo / XR Harness 基准对齐**：严格对照 42 任务、5 维度、252-episode XR 排程与官方 6,300-episode 排程，新增可执行的 `llm-robot robodojo protocol / audit / score` 与 20 项协议测试。当前 **0/42 任务可运行、0/252 episode 已执行、无 SR/Score 可报**（15 项检查：3 met / 3 partial / 9 missing）；逐项差距与补课路线见 [docs/ROBODOJO_ALIGNMENT.md](docs/ROBODOJO_ALIGNMENT.md)。测试总数 **414**。
- **真机对齐 LLM 输入（多模态）**：DeepSeek 可用时默认 `LLM_ROBOT_INPUT_MODE=robot`，LLM 只收到 RGB 相机图像（`front`/`overhead`/`wrist`）+ 关节 `q`/`qd` + gripper + TCP + workspace 与执行反馈；`pick`/`place` 输出 `camera+pixel`，由标定矩阵反投影成机器人坐标执行。不再把仿真 targets/objects/颜色/抓取性/尺寸/`task_success` 喂给模型；真实 DeepSeek `pick_place` 烟测 **2 步成功、sim task_success=True、verified=True**（约 13 s 含 API 与仿真）。legacy oracle 路径保留为 `LLM_ROBOT_INPUT_MODE=oracle`。详见 [docs/REAL_ROBOT_INPUT.md](docs/REAL_ROBOT_INPUT.md)。
- **全环境实测与 skills 优化**：11 个 DexSuite 单臂环境真实多模态实测，基线 **2/11** 成功 → 最终代码在 **7/11** 环境至少成功一次（reach、pick_place、push、lift、stack、mug、fruit）；新增两点三角化 `move`、`push` 4 阶段技能、多物体每轮只规划下一对 pick+place、非 thinking 规划 + 校验失败自动修复、workspace 边界 2cm 夹紧与空抓/容器视角提示。`pan`、`drill_to_point`、`tool_hang`、`make_coffee` 仍未解决（姿态/插接/宽物体抓取等技能缺口），详见 [docs/REAL_ROBOT_INPUT.md](docs/REAL_ROBOT_INPUT.md) §6。
- **对齐门 / 逐步监督 / 多轮经验记忆（LLM 提议，确定性层仲裁）**：`place` 在下放前于预放置悬停位用新图做 VLM 对齐确认；LLM 返回 `action`（`release`/`correct`/`raise`/`abort`）、`holding`、`corrections`、`raise_dz`、`object_pixel`/`object_camera`，执行器原样执行**但**释放必须先通过确定性安全仲裁：`safety.ReleaseInterlock`（System 0，不调用模型）检查夹持信号（`holding=false` 硬约束）、对齐置信度、几何 XY 误差（把 `object_pixel` 反投影到放置平面，或仿真路径读持有物体位姿）、以及修正次数/抬升次数/累计位移/耗时四类预算；任一项不通过则拒绝开爪、记录 veto 原因。未对齐则按模型给的 ±5cm 水平慢速微调、或按 `raise_dz` 抬升悬停复看、或 `abort` 保持夹持不释放重规划；确认后只对最后约 1.2cm 做慢速下降，稳定后再开爪。API/解析失败 fail-closed。**每次规划任务结束（成功、失败、stop、abort）都必做一次 `reflect_real`**，失败时先把完整执行过程（每技能结论/phase 时间线、TCP/夹爪、对齐门、观测告警）交给 LLM，再提炼 `refined_skill`（trigger→check→action）写入 `skill_refinements`，并把结构化失败样本写入 `skill_memory`（失败类型→恢复策略，`agent/skill_memory.py`）；下一轮 `plan_real` 用 `Learned skill refinements` 携带；界面日志 `[learn] 精炼技能[...]`。详见 [docs/REAL_ROBOT_INPUT.md](docs/REAL_ROBOT_INPUT.md) §7。
- **视觉 Token 压缩 A/B（Astra）**：复现 [LMMs-Lab 对 GPT-6.3 Astra 视频压缩的推断算法](https://www.lmms-lab.com/posts/openai-visual-token-compression/)（`astra`：相邻帧贪心配对、32px 块 RGB-SSIM 阈值、保留两角、`T(m)=floor(1.2m)`），并接进 real-robot 多模态输入：`LLM_ROBOT_VISUAL_MODE=original|astra`（默认 `original`）。受控真实 VLM 问答 **original 4/4 vs Astra 3/4**（对齐网格的浅灰块被完全丢掉）；真实 `reach` 两模式均 `task_success=True`；文章模型视觉 token 省 43–63%，但 **DeepSeek API 实际 prompt tokens 不降**（无块级 token 缓存），重建 PSNR 41–44 dB。详见 [docs/VIDEO_COMPRESSION.md](docs/VIDEO_COMPRESSION.md) §6 与 [qa_difference.png](artifacts/visual_context_ab/qa_difference.png)。
- **任务级重试 + 反思技能（默认 50，CLI 与 UI）**：`LLM_ROBOT_MAX_RETRIES`（默认 **50** 次重试，总尝试 ≤51）驱动“失败 → `reflect_real` 提炼 `refined_skill` → 同 seed 重置场景但保留 lessons/skill memory/conversation → 重试”；真实 `pick_place/franka` **attempt 1 失败 → 反思 3 条 skill → attempt 2 `task_success=True`（`reflection_helped=True`）**。**收敛与提速由 LLM 决策**：每轮反思输出 `playbook`（`keep` / `revise` / `speed_optimize`、`active_skills`、`speed_goal`、`reason`），controller 只保存并渲染，不硬编码选择/冻结配方；规划同时看到最近 8 轮 outcome ledger（steps/replans/对齐修正/仿真时间）与历史 review。UI 已接自动重试；点“重置环境”默认保留技能与 playbook（`LLM_ROBOT_RESET_KEEP_MEMORY=1`，设 0 清空），重启 UI 后生效。全部 11×16 真实 50 次重试未跑完（compat：stack×16 臂重试后 16/16、reach×16 臂 16/16；真实重试子集），详见 [docs/RETRY_REFLECTION_BENCH.md](docs/RETRY_REFLECTION_BENCH.md) §7。
- **机械臂/夹爪迁移学习 + 多轮统计（2026-12-25/26）**：`benchmarks/transfer_learning_bench.py` 做多轮源学习 → **LLM 提炼 `common_skills` + `abstract_principles`** → 目标 scratch/transfer A/B；pilot6 加目标 onboarding、规划拒绝回灌×3、对齐断路器 1/1、5 轮 adaptation，源 **3/3**、UR10 双条件首次成功（第4轮，各1/5）、fr3 0/5。pilot7 继续扩提示词：新增机器人/三维空间/操作技巧知识（**push 微调、tilt 再调平**、grasp/place/recovery），**真实力矩/接触力反馈**进入所有 prompt（qtorque N·m + gripper/arm 连杆接触力 N；`observe` 懒采样），并让低层 `rotation_rpy_rad` 真正参与 IK（tilt 可执行）；LLM 已会引用“154N/98N/0N 接触、closedness 1.0、空抓”判断接触。但 pilot7 成功率未提升（源 2/3；UR10 scratch 1/5 首次第2轮、transfer 0/5；fr3 0/5）；详见 [docs/TRANSFER_LEARNING_BENCH.md](docs/TRANSFER_LEARNING_BENCH.md) §5.6。
- **稳定基线 tag `v0.1.0-spatial-memory`（2026-12-26）**：按用户真实验证结果，当前工作树恢复为 `7644c32` 的代码（tag 指向 `471d9c4`；用户实测“第一次失败、后续重试成功”）。之后 `246d2e4`/`bd9fff0` 的额外强校验不保留在当前工作树，仅留历史。
- **上一轮多视角图像输入实验（2026-12-26，基线之后）**：不改规则、不硬编码视角/坐标/阈值，只在下一轮 **plan** 输入中附带“前一轮实际发送过的”多视角帧：该轮 **start**（plan 观测）与 **end**（反射/校验观测）的全部相机图，标签 `PREVIOUS ROUND`、明确 **historical only / not current**；当前图仍在前并是唯一权威，LLM 自己决定是否用于 3-D 对照。同 seed `keep_memory` 保留、换 seed/普通 reset 清空、不导出；成本 N→3N 图。另：基线探针暴露 `avoid_actions` 硬失败会在第 2 轮 plan 前抛 `ValueError` 杀死重试，因此仅 cherry-pick `bd9fff0` 的**软避让**（修 3 次仍冲突则接受计划；未恢复收敛断路器/阈值/预算改动）。真实 2 轮探针 `previmg_probe3`：round1 成功、round2 附上 round1 的 `start/end` 各 3 视角历史图后也成功（两轮均 3 steps；非严格 A/B，不能据此断言 3D 理解提升）。详见 [docs/PREVIOUS_ROUND_MULTIVIEW.md](docs/PREVIOUS_ROUND_MULTIVIEW.md)。
- **最终校验误判修复（2026-12-26；12-27 起改纯 LLM 裁决）**：最终校验改为**思考模式**（`LLM_ROBOT_VERIFY_THINKING=1` 默认、60s、4096 tokens）；verify prompt 带确定性证据（last step outcome_success、Watcher verdict、monitor、steps_succeeded/steps）+ 3-D 支撑/遮挡规则。12-27 按用户“全部 LLM、只做提示词”要求，移除 `_final_verify_conflicts` / `DETERMINISTIC FINAL VERIFY OVERRIDE` 硬否决：证据只进 prompt，最终 success 完全由 LLM 决定；过程内 `skill_refinement` 提炼也移除，只在轮末 reflection 学习。monitor 正常释放假滑脱修正保留（step-end expected_holding=False）。详见 [docs/FINAL_VERIFY_THINKING.md](docs/FINAL_VERIFY_THINKING.md)、[docs/LLM_OWNED_PIPELINE.md](docs/LLM_OWNED_PIPELINE.md)。
- **LLM-owned pipeline（2026-12-27）**：① UI 新增“思考模式”复选框，后拆为 **规划/反思**（`LLM_ROBOT_THINKING`）、**过程监督**（`LLM_ROBOT_FEEDBACK_THINKING`，feedback/replan + motion proposal）、**对齐门**（`LLM_ROBOT_ALIGN_THINKING`）、**最终校验**（`LLM_ROBOT_VERIFY_THINKING`）；点选即时写 env、下一次 LLM 调用生效，运行中禁用；② **过程中不提炼任何经验**：feedback/final-verify prompt 不再请求 `skill_refinement`，控制器不再记录 decision.skill_refinement；所有 `[learn]`（refined_skill/lessons/playbook/common/abstract/spatial/skill_memory/scene_memory）只在轮末 reflection；③ **规划→执行→检查全部提示词裁决**：移除 plan 的 `_plan_repeats_avoided`/`_spatial_anchor_conflict` 硬拒绝（avoid/spatial 只作 prompt 指导，文中明确“guidance only, not a hard filter”），移除 final-verify 确定性否决（证据只进 prompt + 思考模式）；real-mode 完成状态只由 LLM `verified_success` 决定（sim `task_success` 仅 legacy fallback）。当时保留的 workspace/释放互锁等底层安全限制，已被下一条 PROMPT-ONLY 撤掉。真实探针 llmowned_probe1：round1 失败/verified=False，所有 `[learn]` 事件均在 `[done]` 之后（无过程内学习），去掉 skill_refinement 提示后 LLM 仍正常返回。详见 [docs/LLM_OWNED_PIPELINE.md](docs/LLM_OWNED_PIPELINE.md)。
- **过程思考超时 + 纠正步骤修复（2026-12-27）**：新日志中 feedback 给出越界 corrective pick（x 0.6945 > workspace 0.65）被 `validate_real_steps` 直接抛错 → rules fallback/任务终止；同时 thinking 对齐门仍 30s timeout、重试规划 timeout、reflection 失败导致“保留 0 条技能记忆”。修复：feedback/verify 共用 `_complete_json_with_repair`（校验错误回给 LLM 修 JSON，越界不执行；无合法步骤则要求返回 failure+steps=[]）；thinking 的规划/反思/对齐 timeout 提到 ≥60s、max_tokens≥8192，本地 `.env` 各 timeout 调 60；`reflect_real` thinking 失败自动非思考重试一次，保证轮末仍能学习。UI 思考模式拆成 **规划/反思、过程监督、对齐门、最终校验** 四个复选框（默认对齐门关，避免 thinking 空响应把 gate 连续打成不可用）；对齐门 thinking 失败也会自动非思考重试一次。真实探针 llmowned_probe2（process+align thinking）：feedback thinking 正常诊断/重规划，但 alignment thinking 两次空 content → place 中止；无挂死，轮末仍正常学习。详见 [docs/LLM_OWNED_PIPELINE.md](docs/LLM_OWNED_PIPELINE.md) §7。
- **PROMPT-ONLY：不要任何硬校验/硬编码，全部改成提示词（2026-12-27）**：默认 `LLM_ROBOT_PROMPT_ONLY=1`（代码/.env/.env.example），real-LLM 链路撤掉全部语义硬校验——① plan 不再拒绝/裁剪越界 target、不再限 1–10 步/非空/push 距离；② feedback/verify corrective steps 不再校验/修复/拒绝，越界按 LLM 原样执行；③ 对齐门不再跑 release interlock/geometry 投影否决/geometry 替代/holding 否决/置信度否决/correction-raise-time-travel 预算/±0.05m clip/workspace clip/连续 gate unavailable 中止，LLM `action` 与 corrections 直接执行；④ no Watcher/Monitor 判定入 prompt、no deterministic evidence、no hard replan cap、no stagnation stop；⑤ motion/relative move 不再 clamp；全部改为 prompt 自检段（`PROMPT-ONLY MODE` addenda + 重写 align/motion prompt），并明确 self-enforce workspace/步数/预算/停止条件。仍保留的只有 JSON/3-D 几何换算与 executor 机械边界（IK、关节限位、速度、超时）及用户配置的任务重试上限；旧严格层仅 `LLM_ROBOT_PROMPT_ONLY=0` 作 legacy 回归对照。真实探针 prompt_only_probe1：success=True、verified=True、2 steps、0 replans、xy 18.25mm；无 Watcher/interlock/override，所有 [learn] 在 [done] 后。详见 [docs/PROMPT_ONLY_NO_HARD_CHECKS.md](docs/PROMPT_ONLY_NO_HARD_CHECKS.md)。
- **第 4 轮卡顿/越跑越差 + 完整日志（2026-12-27）**：① **对齐历史作用域 bug**：`_align_check_real` 把全局 `alignment_history[-8:]` 传给新 place，PROMPT-ONLY 下 LLM 自检预算读到旧 place 的 “4-correction budget spent / x oscillated”，新 place 第 1 次就 abort → final verify 又重发 place → 死循环；修为 `_align_previous_attempts()` 只取当前 `step_index`，prompt 明确 budget per-place-step、旧对话是过期根因，连续两个新 place 均 abort 不得再发相同 place。② **geometry 只做提示词信息**：恢复 object_pixel(s) XY residual 测量/日志/`previous_attempts`（不 veto、不替代 corrections），prompt 要求在腕部图方向可能反时以测量 residual 为主；探针3 暴露的同向连续错修（-y×3/+y×3）据此修。③ **时间/卡住**：日志每行加墙钟 `[MM-DD HH:MM:SS.mmm +会话秒]`，event 带生成墙钟，对齐 LLM 请求/返回各记一条+耗时，turn header 移到同步 planning 之前，UI 实时墙钟与 `t(仿真)/任务/会话` 墙钟；**`LLM_ROBOT_ROUND_WALL_BUDGET_S=300` 防卡死看门狗**（非成功判定，0 关闭）。④ **完整日志不截断**：`_handle_reset`/`_clear_display_state` 不再清空日志，snapshot 去 1200 行上限，全部行落盘 `artifacts/logs/ui_session_full.log`（`LLM_ROBOT_SESSION_LOG` 可配；本地 `.env` 固定路径；每行 flush；tooltip/日志首行显示路径）。详见 [docs/ROUND4_STALL_AND_FULL_LOG.md](docs/ROUND4_STALL_AND_FULL_LOG.md)。
- **抓取保持 closedness 修复（2026-12-26）**：用户第 4 轮“对齐好了但最后收尾夹一下导致偏移”：执行器在 pick `close` 后仍对 lift/carry/pre_descend/descend/align 阶段命令 `gripper=1.0`，夹爪持续加力，closedness 0.57→0.63→1.00 把方块挤滑。修复：pick close 结束时记录 `_hold_grip_target = 实测 closedness + HOLD_SQUEEZE_MARGIN(0.12)`（如 0.57→0.69）；所有 holding 阶段（请求 1.0 或 gripper=None）保持该值，不再重新夹紧；open/approach 清空，push 保持 1.0；`_effective_grip_target`/`_hold_grip_command` 单测覆盖。探针：精确 hold 实测值（probe6）`0.61→0.66` 仍滑（无夹持力）；+0.12 余量（probe7）round2 **2 steps/0 replan/1 correction/xy 5.33mm/verified=True**，下降前 closedness 0.63 不再冲到 1.0；round1 在 alignment correction 中仍滑出（1/2 轮）。另：用户日志最终校验仍是“不思考”，说明 UI 还没重启加载 `8c4ae62`；需完全重启 UI。详见 [docs/GRIP_HOLD_TARGET.md](docs/GRIP_HOLD_TARGET.md)。
- 原有 7 个 CLI 子命令与默认值、旧 checkpoint、`demo.*` 私有符号与 84 个原始测试全部兼容；新增 `dataset` / `record-demo` / `robodojo` / `video-compress` / `agent-run`（DexSuite agent 无头入口，UI 同一路径）。`tests/test_architecture.py` 用子进程 import 与 AST 锁定分层边界。

## 架构

```
用户指令
   │
   ▼
┌─────────────────────────────── System-2（慢，5–20 Hz 级）───────────────────────────────┐
│ DeepSeek Chat Completions（OpenAI 兼容）→ JSON 技能计划：reach / grip / home / wait / stop │
└──────────────────────────────────────────────────────────────────────────────────────────┘
   │  PlanStep（只给坐标/参数，不给轨迹）
   ▼
┌─────────────────────────────── System-1（快，每 chunk ~1 ms）──────────────────────────┐
│ 技能 → IK → q_target；动作策略对 (q, qd, q_target) 输出 K=10 × 0.05 s 的连续关节位置块   │
│ 执行模式可切换（--execution-mode / LLM_ROBOT_EXECUTION_MODE）：                             │
│   llm_ik（默认）: LLM 相对位姿提议 → IK → 插值；无需训练专家，失败自动回退插值             │
│   expert: 学习型动作专家（FlowActionExpert / ACT / Diffusion / Flow Matching）            │
│   hybrid: LLM 目标 + 有界专家残差（终态仍钉在 LLM 目标）                                   │
└──────────────────────────────────────────────────────────────────────────────────────────┘
   │  ActionChunk（K×3，20 Hz 等效）
   ▼
┌─────────────────────────────── 执行运行时（100 Hz 控制循环）───────────────────────────┐
│ 缓冲界面：块内线性插值到 100 Hz；双缓冲异步预取；命令行速率限制（≤4 rad/s）保证平滑         │
│ 仿真机械臂：3-DOF 平面臂 + PD 关节位置控制（可选 --realtime 挂钟节拍验证实时性）           │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

## System-1 执行模式（默认 LLM + IK）

同一个 `MotionPolicy` 接口下有三种可切换的执行模式（DexSuite 执行器与平面臂运行时共用）：

| 模式 | 谁提议动作 | 需训练 | 说明 |
|---|---|---|---|
| `llm_ik`（默认） | LLM 输出相对位姿（`reference_frame: tcp/base`，单次 ≤2cm） | 否 | 传统 IK + 限速插值执行；模型缺失/失败自动回退插值 |
| `expert` | 学习型动作专家（FlowActionExpert/ACT/Diffusion/Flow） | 是 | 之前默认路径 |
| `hybrid` | LLM 目标 + 有界专家残差 | 是 | 专家只做有界轨迹整形，终态仍钉在 LLM 目标 |

LLM 只在技能阶段边界做事件驱动提议（不进 100 Hz 回路）；IK、限位、工作空间、释放安全仲裁为确定性 System 0。
切换：`uv run llm-robot agent-run "<指令>" --execution-mode llm_ik|expert|hybrid` 或环境变量 `LLM_ROBOT_EXECUTION_MODE`。

**环境默认输出深度图**：DexSuite 每相机 metric depth（`LLM_ROBOT_DEPTH_ENABLED=0` 关闭）。
像素目标的 XY 始终来自标定射线与 pick/place 平面的交点（深度图不移动目标：深度命中
物体表面，会让抓取点沿射线外移 1–3 cm，正是抓空根因）；深度图用于感知/点云与提示词
状态。单视角像素每偏 5 px 约等于 7 cm 误差，因此 pick/place 优先给 `camera2 + pixel2`
双视角，控制器做双射线三角化（5 px → ~1 cm）；仅单相机可见时退回单视角平面解算。

## 三条技术路径的取舍

| 路径 | 做法 | 优点 | 代价 | 本仓库状态 |
|---|---|---|---|---|
| 路径 1：离散动作 Token | 每个关节维离散成 256 bin，DeepSeek 自回归吐出 | 不改模型结构 | 10×3=30 token/chunk，40 tok/s 时 0.75 s > 0.5 s 块时长（无法实时）；量化误差 ~0.01 rad | 量化与延迟基准实现 |
| 路径 2：连续动作专家 | DeepSeek 选技能，外部专家输出连续块 | 精度高（实测重建误差 ~0.008 rad）、延迟 <2 ms、不破坏 DeepSeek 骨干 | 需独立训练专家；需保证状态条件对齐 | **主实现** |
| 路径 3：共享骨干连续化 | 连续潜在动作放进共享 Transformer，端到端梯度 | 消除梯度冲突 | 需重设计训练范式 | 仅设计预留 |

## 快速开始（uv）

依赖与 Python 版本由 `pyproject.toml` + `uv.lock` 管理：

```bash
cd /home/weiqi/llm_robot
uv sync                        # 创建 .venv 并安装全部依赖（torch / httpx / pyside6 / dexsuite）
uv run pytest tests -q         # 单元测试（含 mock HTTP 端到端与 RDE 适配）

export DEEPSEEK_API_KEY=sk-...          # 或写入 .env（参考 .env.example）
# 可选：思考模式（同一模型，用请求参数开关；见 api-docs.deepseek.com/zh-cn/guides/thinking_mode）
export DEEPSEEK_MODEL=deepseek-flash             # 规划 / 最终校验 / 逐步监督 用同一个模型
export DEEPSEEK_THINKING=1                      # 规划 + 最终校验：开思考（默认开）
export DEEPSEEK_REASONING_EFFORT=high            # low | high | max
export DEEPSEEK_SUPERVISOR_THINKING=0           # 执行中每步监督：关思考（更快更便宜）
# 可选：若确实想给监督环节换一个模型名，单独指定：
# export DEEPSEEK_SUPERVISOR_MODEL=deepseek-flash

# 1) 校验 API 连通性（不泄露 key，只打印脱敏信息）
uv run llm-robot test-api

# 2) 训练 System-1 动作专家
uv run llm-robot train-expert --dataset-size 1200 --steps 3000

# 3) 标准冒烟测试集：输出 JSON 指标，不生成报告页面
uv run llm-robot run-suite --mode deepseek --out artifacts/suite_report_deepseek.json
uv run llm-robot run-suite --mode offline --out artifacts/suite_report_offline.json

# 4) 单条指令执行
uv run llm-robot run "Move to (0.30, -0.25), close the gripper, then return home." --mode auto

# 5) 在 RDE 官方数据上评测
uv run llm-robot rde --mode deepseek --out artifacts/suite_report_rde_full.json

# 6) 查看数据测试结果（终端表格，或直接读 JSON）
uv run llm-robot report artifacts/suite_report_deepseek.json

# 7) 三条路径对比基准
uv run python benchmarks/compare_paths.py

# 7b) 三种 System-1 动作策略族对比（ACT / Diffusion Policy / Flow Matching）
uv run python benchmarks/compare_action_policies.py --steps 6000
# -> artifacts/policy_comparison.json（同一合成数据集、同 seed、同预算、留出集评估）

# 8) LeRobot v3.0 对齐数据集：合成导出 / 检查 / 校验（Parquet；tabular 子集）
uv run llm-robot dataset export --out artifacts/lerobot_reach --generator reach --num-pairs 64 --overwrite
uv run llm-robot dataset inspect artifacts/lerobot_reach
uv run llm-robot dataset validate artifacts/lerobot_reach

# 9) 真实 DexSuite 指令录制为 LeRobot v3.0 episode
uv run llm-robot record-demo --out artifacts/lerobot_reach_demo --env reach --mode offline `
  --instruction "move to (0.40, 0.10, 0.35)" --overwrite
```

> 如果 shell 里存在 ROS 的 `PYTHONPATH`（`/opt/ros/humble/...`），`pyproject.toml` 已通过
> `addopts = "-p no:launch_ros -p no:launch_testing"` 让 `uv run pytest` 不受其插件干扰；
> 其他命令若被污染，可用 `env -u PYTHONPATH uv run ...` 包裹。

## 测试结果输出（用于优化算法）

所有测试命令只输出结构化数据，不再生成 HTML 报告或 GIF 动画：

- 终端逐任务表：`uv run llm-robot report <report.json>`
- 完整 JSON 结果：`--out` 指定的文件，字段包括
  `tasks[i].result.outcomes`（每步成功/耗时/chunk 数）、
  `tasks[i].result.metrics`（success / ticks / underrun / max_command_step_rad /
  mean_chunk_inference_ms / planning_wall_ms）、
  `tasks[i].result.plan`（DeepSeek 技能计划与延迟）、
  `tasks[i].result.trace`（100 Hz 逐步状态：t/x/y/q0/q1/q2/gripper/cmd_step/objects）
- 聚合指标：`report.metrics` 与 `report.timing_metrics`，可直接用于 A/B 对比和调参

`--mode` 三种取值：`auto`（有 key 用 DeepSeek，否则规则规划器）、`offline`（强制
规则规划器）、`deepseek`（强制在线，缺 key 直接报错退出）。

## DexSuite 可切换环境演示（PySide6 + DeepSeek + 动作块）

独立演示模块位于 `src/llm_robot/demo/`：仿真环境换成 **DexSuite**（Genesis 后端），可在多个单臂任务环境之间切换；操作执行沿用本仓库的 **DeepSeek 技能规划 + System-1 动作块专家**，不包含任何 VLA 模型。

- 环境可切换：`reach` / `pick_place` / `push` / `lift` / `stack` / `pick_place_mug` / `pick_place_fruit` / `pick_place_pan` / `drill_to_point` / `tool_hang` / `make_coffee`（界面下拉框可随时切换，会重建对应环境）
- 机械臂 / 夹爪可切换：机械臂可选 `franka`（默认）/ `franka_fr3` / `gen3` / `gen3_lite` / `kuka` / `ur5` / `ur10` / `lite6` / `link6` / `sawyer` / `z1` / `so_100` / `aloha_tactile` / `trossen_vx300s` / `trossen_wx250s` / `franka_with_gripper`，夹爪可选 `robotiq`（默认）/ `allegro` / `shadow` / `leap` / `inspire` / `ability` / `schunk` / `barrett` / `dclaw` / `umi` / `sharpa` 等（界面下拉框与 `--manipulator` / `--gripper` 参数均可设置；夹爪选项按机械臂实际可挂载型号自动过滤，集成式机械臂如 `so_100` 固定 5 自由度并使用内置夹爪）
- 动作语义：DexSuite 机器人使用 `joint_position` 控制器（默认 7 自由度 Franka + Robotiq 夹爪），动作块直接输出绝对关节目标；夹爪用归一化 `[-1, 1]` 映射到开合（对任意夹爪自由度通用，读数按该夹爪模型的开合区间归一化）；关节限位、自由度与夹爪标定均在构造时从实际机器人模型读取，切换机型无需改代码
- 观测契约：`obs["state"]["manipulator"]`（qpos/qvel/eef_pos）+ `obs["state"]["gripper"]`（tcp_pos/tcp_quat/qpos）+ `obs["state"]["other"]`（各任务目标，如 `cube_pos`/`goal_pos`/`target_pos`）
- 规划器：DeepSeek 接收环境名、工作空间边界、当前 TCP 与任务目标列表，输出 `move` / `pick` / `place` / `grip` / `wait` / `home` / `stop` 技能计划；无 API key 时自动回退规则规划器
- 一个任务里 System-2 / System-1 的分工：① **System-2（LLM）只在技能层工作**——把自然语言指令变成 3–10 个技能（pick/place/move/grip/wait/home/stop），出现坐标、目标名、offset，从不输出关节轨迹；② **System-1（`FlowActionExpert` 动作块专家）** 把每个技能展开成“approach → descend → close → lift”或“carry → descend → open → retreat”等阶段，按 20 Hz 采样 10 步动作块、每控制周期（100 Hz）限速回放到关节位置控制器，同时执行器用 IK/限位/受阻/超时把每个阶段跑完；③ **状态反馈闭环**：每个技能结束时回读真实状态，判定成功与否，失败或没完成时把状态回传给 LLM 让它给出修正步骤（最多 3 次），再交给 System-1 继续执行
- 思考开关分层（同一模型）：DeepSeek 的思考模式是**同一个模型上的请求开关** `{"thinking": {"type": "enabled" | "disabled"}}`（加 `reasoning_effort: low/high/max`），因此这里不换模型、只按阶段开关思考：**开局规划**（`plan`）与**收尾校验**（`verify_completion`）开思考；执行过程中的**逐步监督**（`decide_from_feedback`）关思考（延迟/成本低得多，且不需要长推理）。请求体由 `DeepSeekClient._body` 组装：开思考时带 `thinking.enabled` + `reasoning_effort` 且不传 `temperature`（思考模式下 API 会忽略），关思考时带 `thinking.disabled` + `temperature`。收尾校验 `verify_completion` 重新开思考，拿“已执行计划 + 最终场景状态”判断 `{"aligned": true/false, "reason", "steps"}`：一致则结束，不一致且给出修正步骤就再跑一轮（受 `max_replans` 限制），不一致但无步则记录“最终校验与任务目标不一致”；若状态已验证（物体确实停在预期放置点），模型的否定意见会被状态覆盖；模型 API 出错时按执行结果成立处理。`DemoPlan.model/thinking` 与 `FeedbackDecision.model/thinking` 记录本次请求实际用的模型与开关，日志标出 `判定[deepseek/deepseek-flash·不思考]` 与 `最终校验[deepseek/deepseek-flash·思考]`
- 执行器：`ActionChunkRunner` 每个控制周期用 `FlowActionExpert` 生成关节动作块，按 `MAX_COMMAND_RATE_RAD_S` 限速回放；抓取/放置按 approach → descend → close/open → lift/retreat 分阶段执行
- 状态反馈闭环（agent 式）：每个技能结束后回读真实状态（TCP、夹爪开合度、各目标位置与到 TCP 的距离、可动刚体位置、物体位移、是否真的夹到物体）作为成功判据；`pick` 不再“发过指令就算成功”，而要求目标物体确实随夹爪抬升。必要时把状态回传给 DeepSeek 判定是否完成并给出修正步骤（最多 3 次重规划，规则回退会自动重试一次或直接终止）；若连续 2 次失败且物体被推移 ≥2 cm（例如多指手反复把方块推走），直接终止而不是继续空转
- 夹爪适配建议：DexSuite 单臂任务（`pick_place` / `lift` / `stack`）按平行夹爪设计，抓取演示用 `robotiq`；`ability` / `inspire` 等多指手能跑 `reach`（靠近、合拢、抬升），但在 5 cm 方块上用脚本化开合抓不住（会压穿/推走方块），系统会判定失败并终止
- 相对位置规划：`move` 支持相对当前 TCP 的增量 `{"relative": true, "dx": .., "dy": .., "dz": ..}`（限幅 ±0.6 m），更适合“差几厘米”的闭环修正；绝对坐标 `x/y/z` 仍照旧支持
- 多轮对话：控制器保留对话历史（指令 + 上一轮计划 + 状态反馈/判定），下一句指令（如“手往前一点”）会把历史带给规划器；界面日志按“第 N 轮”追加不覆盖，重置环境时清空对话
- 跨轮连续性：上一轮已经夹住目标时，新一轮的 `pick` 不会重新张开夹爪（否则物体就被丢下），而是判定为“已在夹爪中”直接跳过并继续后续步骤；夹爪闭合类 `grip` 指令的成败改为看“是否真的合拢到物体上”（夹着方块时夹爪停在 0.5 左右也算成功，不再要求夹到 1.0），状态反馈里也会显式回传 `gripper currently holds an object`，避免模型把悬空的物体误判成桌面高度
- “放到边上/旁边/beside”语义：指令里出现边上/旁边/一侧/隔壁/next to/beside/side of 时，`place` 会按目标位置的水平偏移（默认 6 cm，`offset` 参数限幅 ±0.2 m）执行，物体落在标记球一侧而不是与之重叠；注意 DexSuite 自带的 `task_success` 要求 3 cm 内，所以按“边上”语义摆放后环境自带的成功标记可能仍为 `False`
- 放置高度按几何算、不“丢下去”：`place` 的释放高度 = 落点正下方的支撑面（叠在另一个物体上时取那个物体的顶面，否则取桌面）+ 手中物体半高 + 2 mm，TCP 目标再由实测“物体中心 − TCP”偏移反推，所以释放时物体就在接触面上而不是从空中掉落；`offset` 仅取水平分量（`dz` 忽略），需要叠高时直接把 `place` 目标指向那个物体的 target 即可。目标列表会带上每个可动体的真实尺寸（`size 0.050x0.050x0.050 m`，`obs.target_sizes`）并同步给规划/反馈提示词，模型算“紧贴/拼成长方形”的偏移时用得上；`place` 的成败与“已完成”短路判定都同时校验水平位置和**高度**（叠到别处/蒋到桌面上会被判失败而不是当作完成）
- 判定不空转：最终步骤 `place` 成功且实际物体真的停在预期放置点（水平 10 cm 内）时，直接判定本轮完成，不再把状态回传给模型重新判定——避免模型盯着 `task_success=False`（偏移摆放时必然为 False）或“物体在桌面上”反复要求重抓；`stop` 步骤是规划器的“拒绝执行”结论（例如要求抓固定标记球），同样直接结束本轮，不再触发修正/重试循环；状态反馈里会额外给出 `intended place target`、最近可动体到该点的距离，并在提示里说明 `task_success` 只按环境自带 3 cm 标记容差计算
- 防卡死 / 自适应抓取：按夹爪包围盒自动计算抓取深度，多指手（如 Ability）手指伸出 TCP 很多时不会把手指插进桌面；每个运动阶段有受阻（1.2 s 无进展）与超时（15 s）保护，受阻的 descend 直接进入 close，其它阶段受阻或 IK 无解则中止该步骤并交给反馈闭环
- 物理稳定性补丁：`ability` / `inspire` 的 URDF 带 `<mimic>`，Genesis 用 entity 内局部关节索引解析等式约束会把幻力加到无关自由度上（方块在首个物理步就被弹飞）；导入时会自动生成去除 mimic、网格路径绝对化的 URDF 副本
- 严格物理交互：不提供任何物体吸附/瞬移，抓取完全由夹爪与方块的接触摩擦决定（`dexsuite_env` 只读取观测记录“被夹住的物体”，用于规划放置位置，从不改变物体状态）。为保证纯物理夹持稳定，抓取阶段将 TCP 下探到方块中心附近（`GRASP_DEPTH_OFFSET`），放置高度按实测“物体中心 − TCP”偏移量计算
- 目标可抓取性：适配器会按“目标位置是否对得上可动刚体”自动标注每个 target：`pick_place` 的 `cube_pos` 标为 `graspable object`，`reach` 的目标球与 `goal_pos` 标为 `fixed marker`（固定、无碰撞，物理上无法抓）；规划器会拒绝对固定标记执行 `pick`，规则回退改为“靠近 → 合手 → 抬升”
- 不偷换目标：指令要求抓的是固定标记（如 `pick_place` 的红色目标小球 `goal_pos`、`reach` 的目标球）时，规划器不会“就近抓个方块代替”，而是直接输出 `stop` 并在计划面板/日志里说明“xxx 是固定标记（fixed marker），物理上无法抓取；不会用其它物体代替，本轮结束”（`_enforce_grasp_target`，DeepSeek 与规则规划都过一遍）；中文通用名词（方块/小球/杯子…）现在也能解析到对应目标，混合句“把白色方块放到红色小球左边”能同时识别两个目标
- 中文输入法：GUI 启动时会检测 Linux 侧输入法（fcitx/fcitx5/ibus）并自动设置 `QT_IM_MODULE`/`GTK_IM_MODULE`/`XMODIFIERS`；WSLg 无法把 Windows 输入法接进 Linux 窗口，检测不到输入法时输入框下方会提示，可先在 Windows 里打字再 `Ctrl+V` 或点输入框旁的「粘贴」按钮，或按提示安装 fcitx5
- DeepSeek 调用：界面 `auto`/`deepseek` 模式会在计划面板标注 `[deepseek]`、模型名与耗时；`offline` 模式或无 key 时回退规则规划并显示原因
- 机型缓存：界面会把每个环境上次使用的机械臂/夹爪记录到 `~/.cache/llm_robot/demo_robot_cache.json`（可用 `LLM_ROBOT_DEMO_CACHE` 指定路径），下次启动直接恢复上次的环境与机型，切换环境时自动带回该环境记住的机械臂/夹爪；相同环境+机型重复切换不会重建场景（不重复加载）

```bash
# 启动 GUI（默认 start 环境 reach，可在界面切换）
uv run llm-robot demo --env reach
uv run llm-robot demo --env pick_place --mode deepseek
uv run llm-robot demo --env reach --mode offline
uv run llm-robot demo --env pick_place --manipulator ur5 --gripper robotiq
uv run llm-robot demo --env reach --manipulator gen3 --gripper allegro

# 无界面冒烟：规划 + 动作块执行
uv run python -c "from llm_robot.demo.controller import DemoController; c=DemoController('pick_place', use_deepseek=False); c.start('pick the cube and place it at the goal'); [c.tick() for _ in range(500)]; print(c.runner.metrics())"
```

界面内容：
- 左侧：DexSuite 三路相机实时画面（前视 front / 俯视 overhead / 腕部 wrist）与 TCP/夹爪读数
- 右侧：环境切换下拉框、机械臂与夹爪下拉框（应用机型会重建环境）、指令输入、执行/重置/暂停按钮、规划结果与执行日志

模块结构：
- `demo/dexsuite_env.py`：DexSuite 环境适配（`DexSuiteSim`、`import_dexsuite`、IK 求解、观测转换、相机抓取）
- `demo/planner.py`：DeepSeek/规则的技能级规划（3D 坐标/相对增量 + pick/place 目标名）、可抓取性校验、状态反馈判定与修正步骤
- `demo/runner.py`：`ActionChunkRunner`，动作块生成与关节级回放执行
- `demo/controller.py`：环境创建、动作专家构建、运行编排
- `demo/app.py`：PySide6 窗口（环境切换 + 相机 + 日志）

## 关键设计决策

1. **DeepSeek 只输出技能计划，不输出轨迹**。坐标由 IK 变成关节目标，轨迹由动作专家生成，这是避免"自回归 token 生成高频连续动作"硬伤的核心分工。
2. **动作专家 = 确定性残差头 + 可选流匹配采样**。对手臂控制这类精确任务，确定性前向（零方差、单次）是正确选择；流匹配分支保留用于多解采样。训练时联合优化，残差基于"当前姿态 → q_target"的线性插值基线。
3. **异步 + 双缓冲**。System-2 规划在独立线程，System-1 chunk 推理在工作线程，控制循环从缓冲取最近的块并按 100 Hz 线性插值；块将耗尽时提前预取下一块。
4. **速率限制**。100 Hz 控制周期内单步指令变化 ≤ 4 rad/s × dt，避免执行器抖动，也对模型输出噪声形成物理层保护。
5. **规划安全校验**。技能白名单、工作空间半径 0.70 m、步数上限 8、grip/wait 值钳位、`stop` 立即冻结指令。

## 目录

```
src/llm_robot/
  core/                      常量、Protocol 契约、RobotBackend / BackendCapabilities / ContactState
  models/                    FlowActionExpert（JointTrajectoryResidualExpert）/ policy_registry / hand_policy / tokenizer / DeepSeekClient
  perception/                CameraModel / CameraManager（深度反投影+不确定性）/ depth_fusion / ObjectState / SceneGraph
  agent/                     Planner / Supervisor / Executor / Orchestrator / AgentSession / expert_cache
  simulation/                planar_arm / synthesis / dexsuite（bootstrap + adapter）
  ui/                        app / window / ime / robot_cache / qt_utils
  vision/                    video_compression（original 全帧基线 vs Astra 成对块 SSIM 视觉 token 压缩）
  datasets/lerobot/          LeRobot v3.0 Parquet 写入读取、统计校验、export / record、multimodal side-car（图像/触觉/元数据）
  execution/runtime.py       平面 100 Hz runtime（仍用于标准集 / RDE）
  planning/planner.py        平面 stage-1 planner（兼容保留）
  benchmarks/suite.py        测试集执行与报告
  benchmarks/experiments.py  可复现实验账本 + variant 对照（SR / 延迟 / chunk 连续性 / 失败分析）
  benchmarks/rde.py          Robot Daily Exam (RDE) 官方数据集适配
  reporting.py               终端结果表格
  config.py                 环境变量 / .env 读取（key、base_url、模型、节拍参数）
  cli.py                     CLI 入口（原命令 + dataset / record-demo / robodojo / video-compress / agent-run；重依赖按命令懒加载）
  demo/*                     旧路径薄门面：planner / controller / runner / dexsuite_env / app 原符号全部 re-export
docs/ARCHITECTURE.md         分层、线程模型、性能对照、LeRobot schema、迁移表
docs/XR_HARNESS_TEST_ALIGNMENT.md / ROBODOJO_ALIGNMENT.md / VIDEO_COMPRESSION.md  测试标准、基准审计、视觉压缩
tests/                       原有 84 项 + 规划 / 数据 / 架构 / 录制 / 会话 / UI / RoboDojo / 视觉压缩回归
benchmarks/                 冒烟测试集 JSON、perf_gate、视频压缩 A/B 脚本
data/rde/                   官方 RDE subtasks.jsonl / exams.jsonl（下载所得）
data/robodojo/              RoboDojo 公开任务/评分梯快照（协议审计用）
artifacts/                  训练好的模型、运行报告、LeRobot 示例数据集（gitignored）
```
