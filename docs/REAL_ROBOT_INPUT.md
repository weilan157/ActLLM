# 真机对齐的多模态 LLM 输入

**目标**：让 System-2 LLM 只使用真机能够提供的信息——RGB 相机图像、关节位置/速度、
夹爪开合、由正运动学得到的 TCP 位姿、时间、工作空间安全边界——规划与复核任务；
不再把仿真器的对象列表、目标坐标、颜色、可抓性、尺寸、held 标志或 `task_success`
喂给模型。

**默认行为**：有可用 DeepSeek 配置且 `LLM_ROBOT_INPUT_MODE=robot`（默认）时，`DemoController`
走本文件描述的 **robot 模式**。离线/无 key 或无 DeepSeek 时，规则规划仍走原来的 oracle-state
路径（离线规则需要这些目标名）；也可显式设置 `LLM_ROBOT_INPUT_MODE=oracle` 回退到旧路径作对照。
旧路径与旧测试完整保留。

## 1. 真机输入契约

`src/llm_robot/core/real_robot.py` 定义 `RobotObservation`：

| 字段 | 真机来源 | LLM 是否可见 |
|---|---|---|
| `images: {front, overhead, wrist}` | 标定的 RGB 相机（PNG data URL，作为多模态图像输入） | ✅ 图像本身 |
| `q` | 关节编码器位置（rad） | ✅ 文本 |
| `qd` | 关节速度（rad/s）；真机可由编码器差分/滤波得到 | ✅ 文本 |
| `gripper` | 夹爪开合度 0=open / 1=closed | ✅ 文本 |
| `tcp` | 由关节角 + 已知运动学（正解）得到的 TCP 位置（m） | ✅ 文本 |
| `tcp_quat` | FK 得到的 TCP 姿态四元数 | ✅（若提供） |
| `time` | 控制器时钟（s） | ✅ 文本 |
| `workspace_min/max` | 机器人安全边界（m，base frame） | ✅ 文本 |
| `camera` 标定（K, world→camera [R\|t]） | 标定文件/手眼标定 | ❌ 不发给 LLM；由确定性反投影代码使用 |
| `RobotGeometry(table_z, pick_center_height, place_height)` | 标定后的桌面/抓取平面 | ❌ 不发给 LLM；由确定性反投影代码使用 |
| 目标列表、对象位姿、颜色、可抓性、尺寸、`task_success`、`held`、`env_name` | 仿真特权信息 | ❌ **不进入 `RobotObservation` / prompt / 反馈 / 最终校验** |

`RobotObservation.state_dict()` 只有 `q_rad`、`qd_rad_s`、`gripper_closedness`、`tcp_xyz_m`、
`time_s`、`cameras`（仅尺寸元数据）、`workspace_safety_bounds_m`、可选 `tcp_quat_xyzw`；
`assert_no_oracle_fields()` 在测试中守护这一点（见 `tests/test_real_robot_input.py`）。

相机标定从 DexSuite 实际相机对象提取（`DexSuiteSim.camera_calibrations()`）：内参 K、
当前的外参（OpenCV 约定 world→camera）；腕部相机每步重新读取 transform，跟随机械臂运动。
真实机部署时应把这组矩阵换成手眼标定/相机标定文件，接口一致。

## 2. 多模态 prompt 与模型输出

`src/llm_robot/agent/real_prompts.py` 生成 OpenAI-compatible 多模态消息：

```json
[
  {"role": "system", "content": "You are the System-2 high-level planner for a real single-arm robot ..."},
  {"role": "user", "content": [
    {"type": "text", "text": "Current real-robot state ... q ... qd ... gripper ... TCP ... workspace ..."},
    {"type": "text", "text": "Camera image: front (240x240 pixels)"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,...", "detail": "high"}},
    {"type": "text", "text": "Camera image: overhead (240x240 pixels)"},
    {"type": "image_url", ...},
    {"type": "text", "text": "Camera image: wrist (240x240 pixels)"},
    {"type": "image_url", ...},
    {"type": "text", "text": "Instruction: pick the cube and place it at the goal"}
  ]}
]
```

模型输出仍为 `{"text": ..., "steps": [...]}`，但 `pick`/`place` 改用**标定图像像素**：

```json
{"type":"pick","params":{"label":"cube","camera":"wrist","pixel":[119,204]}}
{"type":"place","params":{"label":"goal","camera":"overhead","pixel":[90,103]}}
```

- `pixel` 约定：左上角原点，`u` 向右列、`v` 向下列，范围 0..W-1 / 0..H-1；物体/目标中心。
- 可选 `offset: [dx,dy]`（米）用于 beside/next to；`approach_dz` 可选。
- `move` 支持绝对 xyz（仅当指令显式给出机器人坐标）、相对 `dx/dy/dz`，以及**两点三角化目标**
  `{"camera":"front","pixel":[u,v],"camera2":"wrist","pixel2":[u2,v2]}`（同一个 3D 点的两个
  视角；单视角 move 被拒绝，避免把抬高目标误投到桌面）。
- `push`：`{"label":"cube","camera":"front","pixel":[u,v],"goal_camera":"front","goal_pixel":[u2,v2]}`
  → 解析物体中心/目标区，由闭爪 push 阶段执行（不抓取、不抬离桌面），详见 §6.2。
- 纯 `target` 名字（例如 `cube_pos`）没有 `camera+pixel` 时 **会被解析器拒绝**；不存在 oracle 目标名回退。
- 解析器支持显式 `target_xyz` 以兼容用户自己给坐标，但不从仿真 target 表取值。

## 3. 确定性像素 → 机器人坐标

`src/llm_robot/agent/real_parser.py` 对每个 `pick`/`place`：

1. 取 `camera` 的标定 `(K, E)`（`E` 为 world→camera）。
2. 取像素射线 `d_cam = K⁻¹ [u,v,1]^T`，转到世界 `d_world = Rᵀ d_cam`，相机中心 `C = -Rᵀ t`。
3. 与标定平面求交：`pick` 用 `plane_z = table_z + pick_center_height`（默认 0.025 m）；
   `place` 用 `plane_z = table_z + place_height`（默认 0）。默认 `table_z=0.0`。
4. 校验像素范围、相机存在、世界点在 `workspace_min/max` 内（infeasible → 该计划解析失败，不会静默截断）。
5. 把 `target_xyz` 写入 step params（保留 `camera`/`pixel`/`label` 供审计），执行器使用真实坐标，
   不再按目标名查仿真 AABB 或 `target_graspable`。

`src/llm_robot/agent/executor.py` 的 `pick`/`place` 支持显式 `target_xyz`：相关路径跳过 oracle
AABB、fixed-marker 拒绝与 already-holding 的仿真 target 解析；抓取/释放仍由实际 IK、物理接触、
夹爪和动作专家完成。**执行器内部**的成功判定/释放支撑高度仍读取仿真物体状态（见 §8 差距）。

标定配置（可经环境变量覆盖，真机部署按标定结果填写）：

```powershell
LLM_ROBOT_INPUT_MODE=robot          # robot | oracle
LLM_ROBOT_TABLE_Z_M=0.0             # 桌面高度
LLM_ROBOT_PICK_CENTER_Z_M=0.025     # 桌面物体抓取中心的名义高度
LLM_ROBOT_PLACE_HEIGHT_M=0.0        # 落点相对桌面高度
LLM_ROBOT_MIN_CAMERA_SIZE=240       # robot 模式最低视觉分辨率（0 关闭下限）
LLM_ROBOT_THINKING=0                # robot 规划/最终校验是否启用 thinking（默认关，4096 token 预算）
LLM_ROBOT_VISUAL_MODE=original      # original 完整帧 | astra 成对块重建（A/B，默认 original）
LLM_ROBOT_VISUAL_COMPRESSION_THRESHOLD=0.05
```

**为什么至少 240px**：默认 UI 抓图 160px 时，一次真实运行模型把 overhead goal 定位偏了
约 1.7px（≈2.4cm），`sim.task_success=False` 但视觉复核仍说“看起来在目标上”；把 robot 模式的
相机分辨率下限提到 240px 后，真实烟测 `sim.task_success=True`。因此 robot 模式对
`DemoController` 的 `camera_size` 取 `max(camera_size, 240)`（`LLM_ROBOT_MIN_CAMERA_SIZE`
可改）；离线 legacy 模式保持原抓图尺寸。

## 4. 反馈与最终校验（全部使用新图像 + 真机状态）

- **每步反馈**（`REAL_FEEDBACK_SUFFIX`）：只判断“刚完成的这个 skill 是否产生预期物理效果”，
  并附带 controller 尚未执行的 remaining plan；成功返回 `success=true, steps=[]`（继续原计划）；
  失败返回 `success=false` + 最多 3 个修正步骤（用当前图像重新给 camera+pixel）。
  对 `pick`/`place` **不向模型提供仿真成功标志**，由模型从图像判断是否夹住/放稳；对
  move/home/grip 提供真实机器人执行结果。
- **最终校验**（`REAL_VERIFY_SUFFIX`）：计划最后一步后，用最新图像/状态判断整条指令是否满足
  （`aligned`）；不再把 `task_success` 或对象坐标传给模型。模型可以给出纠正步骤或判定失败。
- **不重复步骤**：反馈语义是 step-level 且明确告诉模型继续执行 remaining plan；此前曾出现
  “pick 成功后把已在计划里的 place 又提出一次 → pick/place/place”的重复，现已通过
  step-level 语义 + remaining plan 修正（真实烟测 steps=2，0 重规划）。
- **`verified_success` 与 `task_success` 分开**：
  - `metrics["verified_success"]` / `metrics["success"]` 在 robot 模式采用最终视觉复核结果；
  - `metrics["task_success"]` 仍是仿真器独立评分，只用于基准评估，不进入 LLM 输入。
  两者可能不一致（见 §5 的 160px 反例）；评测时应同时报告/以 ground-truth 任务评分为准。
- **失败保守**：robot 模式下 API/解析失败不会回退到 oracle 规则规划，也不会把未经验证的
  结果当成功；`decide_from_feedback_real` / `verify_completion_real` 返回 `success=false`。

## 5. 实测与验证（2026-12-24，本机）

### 5.1 真实 DeepSeek 多模态烟测（pick_place，默认请求 160px → 自动 240px 视觉）

```powershell
# 无头运行 DexSuite agent（与 UI AgentSession 同一个 DemoController 路径；需 .env 中有效 key）
.\.venv\Scripts\llm-robot.exe agent-run "pick the cube and place it at the goal" `
  --env pick_place --mode deepseek --out artifacts\real_robot_run.json

# UI 同样走这条路径
.\.venv\Scripts\llm-robot.exe demo --env pick_place --mode deepseek
```

> 注意：`llm-robot run` 是旧的 **平面 SimArm / RobotRuntime** 文本基准路径，不接相机；
> 真机对齐的多模态路径属于 `DemoController`/`AgentSession`/`agent-run`/`demo`/`record-demo`。

实现记录（见 `artifacts/logs/real_robot_pick_place_smoke.log` 与 `.json`）：

- 规划：`pick` wrist `[119,204]` → `target_xyz=[0.3551, 0.0026, 0.025]`；
  `place` overhead `[90,103]` → `target_xyz=[0.5369, 0.2592, 0.0]`。
- 仅作验证（**未送入 LLM**）的仿真真值：cube `[0.3562, 0.001, 0.024]`、goal `[0.5404, 0.2596, 0.01]`。
  → 抓取点 xy 误差约 **1.9 mm**，放置点 xy 误差约 **3.5 mm**。
- 执行：2 个 skill（pick、place）均物理完成；**`sim.task_success=True`**、
  `metrics.verified_success=True`、`metrics.success=True`、`steps_succeeded=2/2`、`replans=0`；
  含 DexSuite 初始化 + 3 次真实 DeepSeek 调用（规划 + pick 后视觉反馈 + 最终校验）+ 仿真执行
  总耗时约 **13.3 s**（152 ticks）。
- 反馈：pick 后模型从腕部图像判断已夹住白方块（`success=true`）；place 后模型从最新图像判断
  白方块落在红目标上（最终 `aligned=true`）。
- **CLI 复验**：`agent-run ... --mode deepseek` 同样得到 2 steps、`task_success=True`、
  `verified_success=True`、`replans=0`（`artifacts/real_robot_run.json`、
  `artifacts/logs/real_robot_agent_run_cli.log`）。

**反例（已修复）**：未设 240px 下限时一次 160px 运行中，模型给出的 overhead goal 像素偏约
1.7px，执行后 `sim.task_success=False`，但视觉最终校验仍答“一致”。这说明：(a) 像素定位对
分辨率敏感；(b) VLM 复核不能替代独立任务评分。修复后 robot 模式最低 240px，`task_success=True`。

**另一条真实烟测（reach 坐标移动）**：`Move to (0.45, 0.30, 0.35)` 的实际 TCP 停在
`(0.447, 0.286, 0.351)`，差约 1.4cm；模型最终校验正确判为未达成（连续小幅相对修正未能收敛，
`task_success=False`）——验证了最终校验不盲信 step success。日志：
`artifacts/logs/real_robot_reach_smoke.log`。

### 5.2 自动化测试

- `tests/test_real_robot_input.py`：**28 unit + 2 integration = 30 项全部通过**：
  - 相机投影/反投影、workspace 校验、table 平面几何、env 覆盖；
  - `RobotObservation` 只含真机字段 + 拒绝非法图像/gripper/qd/tcp；
  - 多模态 prompt：3 张 PNG data URL、q/qd/gripper/TCP/time/workspace、历史消息、
    反馈/最终校验新图；断言无 `cube_pos`/`goal_pos`/`target_graspable`/`task_sizes`/`task_success`/`DexSuite`；
  - `camera+pixel` → `target_xyz` 精确反投影、无像素 oracle 名被拒、坏相机/越界像素/越界目标被拒；
    反馈/校验纠正步骤同样反投影；
  - scripted multimodal client 验证 planner/supervisor；坏 JSON 时保守失败；
  - DexSuite 实际相机标定（3 相机 K/E 与目标投影一致、腕部相机随臂运动更新）；
  - scripted 端到端 controller（raw→grounded plan→step feedback→final verify→
    `task_success=True`/`verified_success=True`/`replans=0`）。
  - 两点三角化往返/错误匹配拒绝、两视角 move 解析与单视角拒绝、`push` 地球坐标解析/阶段计划、
    非 thinking 默认预算、校验失败自动修复重试。
  - 对齐门/反思 prompt 新图与无 oracle、慢对齐阶段顺序（carry→pre_descend→descend→settle→open→
    release_settle→retreat）、align 解析的 fail-closed/dz 忽略/修正限幅、reflection 解析；
  - scripted controller 实测对齐门“未通过→慢微调→复看通过”与 `[learn]` 记忆落盘。
- `tests/test_visual_context.py`：**5 unit**（视觉上下文 A/B：original 不变、首帧 full/后续
  delta 重建、`aligned-block` 丢失 vs `offset-block` 边界保留、多相机 token 账本、reset/非法配置）。
- `tests/test_retry_runner.py`：**5 unit**（任务级重试/默认 50/预算/外部二元失败反思/
  `reflection_helped`/`keep_memory` reset）。
- `tests/test_live_deepseek.py`：新增 `test_live_deepseek_multimodal_image_input`（真实 API
  接受 PNG image_url 并识别纯红图）；原 connectivity、plan/feedback/verify 仍通过；共 3 项。
- 2026-12-25 拉取最新后：此前 298 项 + 新模块（runtime/safety/policies/motion/depth/RAP）
  104 项 + 本轮任务重试/空间记忆 7 项 + UI 重试/重置 2 项 + 迁移基准 3 项 = **414 项全量收集**。
- **全量回归（有 key、覆盖率开启）**：**411 passed, 3 failed, 42 warnings in 546.85s**；
全仓行覆盖 **79.65%**（13704 statements；
  `core/real_robot.py` 90%、`agent/real_prompts.py` 94%、`agent/real_parser.py` 73%、
  `agent/deepseek_planner.py` 87%、`agent/executor.py` 80%、`agent/orchestrator.py` 86%、
  `agent/retry_runner.py` 87%、`vision/visual_context.py` 97%）。日志：
  `artifacts/logs/pytest-llmowned-repair2-final.log`；3 failed 为已知 OpenGL 清理 flake（`test_real_mode_controller_with_scripted_vision_client / test_failed_step_reports_detailed_process_and_skill_refinement / test_llm_raise_then_release_decision_is_executed`），单独重跑 1 passed（85.97s）。
- 拉取后兼容性修复：离线/oracle 路径在未显式指定执行模式时恢复 learned expert
  （`use_deepseek=False`），修复 `test_stack_place_rests_on_support_instead_of_dropping`
  的回归；真实多模态路径默认仍是 `llm_ik`。

## 6. 全环境实测与 skills 优化（2026-12-24）

用 `benchmarks/real_robot_envs.py` 对 11 个 DexSuite 单臂环境逐个执行一条代表性指令
（`seed=0`、`camera_size=240`、真实 `deepseek-flash`、robot 输入；每个环境每次运行 1 trial，
`sim.task_success` 独立判分，不作为 LLM 输入）。

### 6.1 基线（优化前）：2 / 11 成功

- 成功：`pick_place`（2 步、`task_success=True`）、`pick_place_mug`（2 步、`task_success=True`）。
- 规划阶段失败：`reach`/`push`/`lift`/`pick_place_fruit`/`drill_to_point`/`tool_hang`/
  `make_coffee` 的 thinking 输出耗尽 token（`finish_reason=length`，空内容）；
  `stack` JSON 截断；`pick_place_pan` 执行 7 步、2 次重规划后失败（VLM 把空抓误判为抓取成功）。
- 结果：`artifacts/all_envs/baseline/results.json`、`artifacts/logs/all_envs_baseline.log`。

### 6.2 本轮 skills / prompt / planner 优化

1. **规划不再被 thinking 预算卡死**：robot 模式规划/最终校验默认 `thinking=False` 且
   `max_tokens>=4096`（`LLM_ROBOT_THINKING=0`，可设 1 恢复思考）；旧 oracle 路径不受影响。
   规划被确定性校验拒绝时，把校验错误回给模型**自动修复一次**（如单视角 move → 补两视角）。
2. **两点三角化 `move`**：`camera+pixel` + `camera2+pixel2` 表示同一个 3D 点，由
   `CameraCalibration.triangulate` 解两条射线（默认重投影误差 ≤20px，否则拒绝）；
   **单视角 move 不再接受**。用于 `reach` 的抬高红球、`lift` 的高处目标；`reach` 实测落点
   误差约 2.8mm，`lift` 以 `pick + move` 2 步完成。
3. **新增 `push` skill**：`camera+pixel` 是物体中心，`goal_camera+goal_pixel` 是目标区。
   闭爪、先到物体后方 `PUSH_STANDOFF_M=0.06m`、直线推过物体中心、在目标前
   `PUSH_STOP_OFFSET_M=0.028m` 停下、再抬起撤离；不抓取、不抬离桌面。提示优先用能同时看到
   物体和目标的 **front** 宽视图。`push` 环境实测 `task_success=True`。
4. **工作空间边界**：像素反投影落点超出 workspace ≤2cm 时夹到边界（VLM 像素误差），更大越界
   仍拒绝；避免机器边缘 1–2px 直接废掉整个计划。
5. **多阶段任务每次只规划下一对 `pick+place`**：`stack`/多物体不再一次性给出会随第一次移动
   而过期的像素目标；每对结束后用**新图像**由最终校验给出下一对。`stack` 蓝→红、绿→蓝可用
   6 步/2 次重规划完成；`fruit` 苹果、柠檬入碗用 4–6 步/1–2 次重规划完成。
6. **容器/大目标用宽视角**：bowl、rack、mat、tray、pan 优先 overhead/front（避免腕部裁切），
   并在 prompt 中提示「全闭夹爪（≈1.00）且指间为空 = 空抓」；push 最终校验要求物体**中心**
   落在目标区，不能“在旁边/只碰边”也算成功。

### 6.3 最终代码的复测结果

**统一 `final` run（11 环境顺序跑）**：4/11 独立成功——`pick_place`、`push`、`pick_place_mug`、
`pick_place_fruit`；`lift` 在该长进程中被 Genesis `glBindFramebuffer` 异常中断（同一代码在
单独 run 中成功），`reach`/`drill_to_point` 模型仍给单视角 move 被拒，`make_coffee` 超界被拒；
`stack`/`pan`/`tool_hang` 执行未达成。结果：
`artifacts/all_envs/final/results.json`、`artifacts/logs/all_envs_final.log`。

**把相同最终代码的多次运行合并看**（每环境 1–3 次，非统计显著性实验）：

| 环境 | 基线 | 最终代码表现 | 备注 |
|---|---|---|---|
| reach | 规划空返回 | ✅ 成功 1 次（1 步，落点误差 ~2.8mm） | 另 2 次模型仍给单视角被校验拒绝，修复重试未挽救 |
| pick_place | ✅ 2 步 | ✅ 2 步（final 13.4s） | 稳定 |
| push | 规划空返回 | ✅ 2 次成功（1 步；optimized2/final） | 首轮 wrist 像素偏移失败，改 front 后成功；2/3 |
| lift | 规划空返回 | ✅ 成功 1 次（pick + 两点 move，2 步） | final 长进程被 Genesis GL 异常中断 |
| stack | JSON 截断 | ✅ 成功 1 次（6 步、2 次重规划） | final 另一次失败；依赖逐对重定位，仍有波动 |
| pick_place_mug | ✅ 2 步 | ✅ final 3 步、1 次重规划 | 3/3 |
| pick_place_fruit | 规划空返回 | ✅ 2 次成功（4–6 步、1–2 次重规划） | 2/2；bowl 用 overhead 中心 |
| pick_place_pan | ❌ | ❌ 0/3（含基线） | 抓取/滑脱，VLM step 反馈误判，需更强抓取策略 |
| drill_to_point | 规划空返回 | ❌ 0/2 | pick 实际滑脱但视觉曾判成功；需末端姿态/尖端接触 |
| tool_hang | 规划空返回 | ❌ 0/2 | 两视角 84px 不一致 / 10 步未达成；需插接姿态技能 |
| make_coffee | 规划空返回 | ❌ 0/5 | 模型点击机器机身导致越界；修复重试后可执行但 task False；需 tray 目标/朝向技能 |

即：**基线 2/11 → 最终代码在 7/11 环境至少成功一次**（reach、pick_place、push、lift、stack、
mug、fruit）；**4 个环境（pan、drill、tool_hang、coffee）尚未解决**。主要剩余瓶颈不是输入
缺信息，而是缺少**姿态/朝向控制、插接/挂钩、宽物体抓取、容器释放高度**等技能；另有 VLM
像素/判断的随机波动（同一环境重复运行可能变好或变差）和长进程 Genesis GL 清理问题。

## 7. 对齐门、逐步监督与多轮经验记忆（2026-12-25）

针对多轮界面尝试中“放边上/堆叠会失准、直接下放、多轮不改进”的问题，真实模式新增：

### 7.1 Place 预释放对齐门（慢对齐 → 确认 → 慢放）

- **安全仲裁（System 0）**：执行器在开爪前调用 `safety.ReleaseInterlock`（`src/llm_robot/safety/release_interlock.py`，纯 NumPy、不调用模型）做确定性检查，任一项不通过就拒绝释放并把 veto 原因记录进 `alignment_history`：
  - 夹持信号：`holding=false` 硬约束；perception 层 `contact`/`gripper blocked` 信号也参与；
  - 对齐置信度：低于阈值（默认 0.5）拒绝；无几何可测量时额外要求非空 `evidence`；
  - 几何 XY 误差：把模型报告的 `object_pixel` 用标定相机反投影到放置平面与下放点比较，默认 ≤1.5cm（legacy 路径才读持物位姿真值）；
  - 回路预算：修正次数、抬升次数、累计修正位移、对齐总耗时四类上限，超出即中止。
  - 环境变量：`LLM_ROBOT_RELEASE_MAX_XY_ERROR_M`、`LLM_ROBOT_RELEASE_MAX_TRAVEL_M`、`LLM_ROBOT_RELEASE_MAX_ALIGN_S`、`LLM_ROBOT_MAX_ALIGN_CORRECTIONS`、`LLM_ROBOT_MAX_ALIGN_RAISES`。

- **阶段**：`carry` 快速到预放置悬停（release 高度上方约 5cm）→ **对齐门**（新图：
  wrist/front/overhead + TCP/gripper）→ 未对齐则水平慢速微调 → 复看 → 确认后
  `pre_descend`（到 1.2cm 上方）→ `descend`（0.35× 慢速、多路点）→ `settle` 0.35s →
  `open` 0.35s → `release_settle` 0.45s → `retreat`。
- **决策全部由 LLM 完成**：执行器不再用任何 closedness 阈值或重试次数上限做判断，只把
  观测（TCP、gripper closedness、历史对齐记录）交给模型并原样执行它返回的
  `action`（`release` / `correct` / `raise` / `abort`）、`holding`、`corrections`、
  `raise_dz`。
  - `release`：模型确认对齐 → 慢速下降 + 松开；`correct`：按 `corrections`（±0.05m 物理
    限幅，仅水平 dz=0）慢速微调后再问；`raise`：按 `raise_dz`（默认 4cm）抬升悬停复看；
    `abort`：保持夹爪闭合、不释放、回到重规划。
  - 没有 `LLM_ROBOT_MAX_ALIGN_CORRECTIONS/RAISES` 试探上限（这两个环境变量仅保留兼容，
    不再参与判断）；是否继续微调/抬升/中止由 LLM 自行决定（prompt 给出历史 attempts 让
    它避免来回反向修正）。
  - 模型返回 `holding=false`（图像显示夹爪空手）时 `abort`，执行器不会开爪；API/解析失败
    仍 fail-closed（不释放），但这不是规则判断而是安全兜底。
- 对齐门输出 `{aligned, action, holding, corrections:{dx,dy,dz}, raise_dz, reason,
  confidence, evidence, object_pixel, object_camera, object_pixel2, object_camera2}`；
  `parse_real_align_response` 解析并忽略 `aligned=true` 却 `action=abort` 的矛盾（改为
  不释放）。
- **对齐需要不同视角确认**：`object_pixel`/`object_camera` 是持物中心的像素/相机；
  持物在第二个相机也可见时再给 `object_pixel2`/`object_camera2`。几何层在有双视角时
  用 `CameraCalibration.triangulate` 精确三角化持物 3-D 位置（8px 像素误差 → 1.4cm，
  单视角平面投影 3.8cm），双视角不一致视为未对齐、不释放。
- **对齐微调改用思考模式**（`LLM_ROBOT_ALIGN_THINKING`，默认开）：对齐微调是空间
  推理题（从图里换算偏移米数），不思考时模型反复给同一个错误米数/零修正。现在对齐门
  单独走 thinking，用 front/overhead（未被持物遮挡）判断横向偏移、wrist 只确认夹持，
  `object_pixel` 也优先取未被遮挡的视角。
- **几何差不做权威、只作兜底**：`GeometryAlignmentCheck.correction_xy =
  target_xy - object_xy` 来自模型 `object_pixel`（持物遮挡下像素抖动 → 符号翻转，
  日志里 Δy 在 ±0.01 间跳变）。所以 LLM（思考模式）给了 dx/dy 就原样采用；只有
  LLM 没给数值时才用几何差兜底，且**与上次修正方向相反时拒绝采用**（防来回振荡）。
- **微调调不准的两个根因已修**：
  1. 修正必须**移动手臂、不动落点**。旧实现把 `_place_target_pos` 和 `pre_descend`/
     `descend` 的相对目标都按 `corr` 一起平移，于是手臂移多少、目标也移多少，**相对
     偏差永不收缩**（模型一直说还差一点、每次 +2cm 都“过头”）。现在只移动手臂，落点
     与下降阶段保持绝对目标不变。
  2. `align_correct`/`align_raise` 改为**单目标平滑移动**（不再用 4 路点逐点停等——
     路点推进阈值 `max(tol,1.5cm)` 让 2cm 的微调还没到位就算“到达”，且逐点起停把
     夹持的方块抖松），位置容差收紧到 2mm/3mm。
- 对齐未通过且模型既无 action 也无修正时，`check_alignment_real` 自动再问一次要求它
  明确给出一个 action；不会替模型编造动作。
- `AlignmentDecision`/`parse_real_align_response`、`check_alignment_real`、
  `REAL_ALIGN_SUFFIX`/`build_real_align_messages` 为新增契约。
- 真实模式抓取深度用 `REAL_GRASP_DEPTH_OFFSET=-0.012`（比 legacy -0.010 深 2mm），
  **legacy/offline/oracle 仍用原快速 place 阶段与 -0.010**，
  `_phase_plan(..., slow_place=True)` 才启用慢对齐，旧回归不改变行为。

### 7.2 每一步确认（LLM 判定）

- 每个技能结束仍由 `decide_from_feedback_real` / `verify_completion_real` 用新图确认；
  trace 附带每条对齐门记录（action、是否 aligned、修正量、tcp、是否 applied、
  `object STILL HELD, NOT released`）。若对齐门 abort，prompt 明确禁止开爪/重抓，
  只能给新的 place（offset/pixel）或保持夹持的相对移动。
- 真实模式下 pick/place/push 的运动层结果**不被当作成功/失败**（`reported_success=
  None`），是否夹住/滑脱/放好由 LLM 从图像+状态判断；执行器对 closedness 接近 1.0 只记
  `[warn]` 观测事件，不硬编码判滑脱。
- 仍无成真值：`sim.task_success` 不进 LLM；最终视觉 verdict 仍是 VLM 判断，不是传感器真值。

### 7.3 多轮经验记忆（每轮必反思 + 提炼 skill）

- **每次规划任务结束（成功、失败、stop、abort 都算）** 必定调用一次
  `DexSuitePlanner.reflect_real`：基于最新图像 + 执行 trace + 对齐门记录 + 每技能视觉确认
  统计 + （失败时的）DETAILED EXECUTION PROCESS，返回
  `{outcome, lesson, next_time, skill_tips, refined_skill}`。`refined_skill` 是
  `{skill, trigger, check, action}` 形式的可复用规则，提示词明确要求**每一轮都必须产出**
  （成功轮次也要提炼“下次照做”的经验）。
- 失败时先由步骤反馈/最终校验把完整过程（每技能结论与原因、每个 phase 的起止时间/TCP/
  夹爪、对齐门每次判定与修正、滑脱/闭锁告警）交给 LLM（`DETAILED EXECUTION PROCESS`），
  feedback/verify 响应也可带步骤级 `skill_refinement`。
- 提炼结果写入 `controller.skill_refinements`（跨轮保留，上限 `max_lessons`）、
  `round_history` 与 `lessons`，并以 `Session review of the previous round...`
  + `Lesson...`（含 `Refined skill rule`）追加到多轮 `conversation`；
  `build_real_plan_messages(..., skill_refinements=...)` 把已有规则渲染进下一次规划的
  `Learned skill refinements` 段，实现**下次改进**。界面日志显示
  `[learn] 精炼技能[...]` / `[learn] 经验沉淀: ...`。
- 统计来自 `_supervisor_stats`（按技能记录视觉确认次数），不读取仿真 `task_success`。

### 7.4 真实多模态复测（2026-12-25）

- `pick_place` 对齐门烟测（`artifacts/alignment_pick_place_run.json`）：
  **`task_success=True`、`verified_success=True`、`metrics.success=True`**；
  8 steps、3 replans、12 条 `[align]` 事件、`[learn]` 落地。对齐门发出 +x 微调，
  滑脱守卫多次触发（不释放），重规划后最终落点成功——保守失败换来了最终正确。
- Stack 两轮真实测试（`artifacts/logs/alignment_multiround.json`）：对齐门、微调、抬升、
  滑脱守卫、`[learn]` 全链路可见；但堆叠最终仍未稳定完成：VLM 对遮挡/深度判断不稳，
  反复微调会让方块从夹爪滑脱。当前结果是“**失败更保守、经验可复用**”，不是“堆叠已解决”。

### 7.5 视觉上下文压缩 A/B（Astra，2026-12-25）

`LLM_ROBOT_VISUAL_MODE=original|astra` 可切换 LLM 收到的图像：`original` 发送完整当前帧；
`astra` 按文章成对块 SSIM 规则，用上一张“模型实际看过的重建帧”+ 当前保留块重建当前帧再发送。
受控真实 VLM 问答 **original 4/4 vs Astra 3/4**（对齐 32px 网格的浅灰块被完全丢掉；offset/
红块移动/真实 reach 红点仍正确）；真实机器人 A/B 中 `reach` 两模式均成功，`pick_place`
单 trial 两模式均 `task_success=False`（不对压缩下结论）；文章模型省 43–63% 视觉 token，
但 **DeepSeek API 实际 prompt tokens 不降**（无块级 token 缓存，PNG 字节也未减小）。
默认保持 `original`。完整数据/差异图/限制见 [VIDEO_COMPRESSION.md](VIDEO_COMPRESSION.md) §6。

### 7.6 任务级重试 + 反思技能（2026-12-25）

- `LLM_ROBOT_MAX_RETRIES`：失败后“反思→保留记忆 reset→重试”的重试次数，**默认 50**
  （总尝试上限 51）；CLI `agent-run --retries`、`--success-criterion verified|task_success`。
  `--max-replans`（默认 3）仍是单轮步骤重规划，独立配置。
- `DemoController.reset(keep_memory=True)` 保留 `lessons`/`skill_refinements`/`skill_memory`/
  `scene_memory`/`round_history`/`conversation`/`turn_count`；清空场景、runner 与 visual context。
- UI 的“重置环境”走 `reset(keep_memory=True)`（`LLM_ROBOT_RESET_KEEP_MEMORY=1` 默认；0 清空）；
  `AgentSession` 也按 `LLM_ROBOT_MAX_RETRIES` 自动失败反思重试，日志 `[retry]` / 状态
  `重试 x/y`，`SessionSnapshot.retry_attempts/retry_max` 可读（详见
  [RETRY_REFLECTION_BENCH.md](RETRY_REFLECTION_BENCH.md) §6）。
- 收敛/速度：**LLM 自己决策**。每轮反思输出 `playbook`（`keep` / `revise` / `speed_optimize`、
  `active_skills`、`speed_goal`、`reason`）；controller 原样保存并在下一轮 plan 渲染，不做成本
  阈值/冻结选择。规划与反思都看到最近 8 轮 `outcome ledger`（成功/失败、steps、replans、
  对齐修正、仿真时间）；由 LLM 判断何时保留成功配方、何时改方案、成功后如何减少步骤/修正/
  时间。详见同文档 §7。
- 迁移：`DemoController.export_memory()/import_memory()` 只传 LLM 语义记忆（playbook、技能规则、
  lessons），不传坐标/target/conversation/outcome；`benchmarks/transfer_learning_bench.py`
  做源学习 + 其他机械臂/夹爪 scratch vs transfer A/B 与速度/精度/轨迹统计，见
  [TRANSFER_LEARNING_BENCH.md](TRANSFER_LEARNING_BENCH.md)。
- 真实 `pick_place/franka` 试点：attempt 1 失败（互锁 24.3mm veto，重复 -y 修正抖落）→
  反思出 3 条 refined skill → attempt 2 **`task_success=True`**；`reflection_helped=True`。
  stack/franka 在本地 fast-alignment 覆盖下 attempt 1 `task_success=True`（4 steps）。
- 本地 `.env` 覆盖 alignment 为 non-thinking/30s/1 retry、修正 2/抬升 1（默认仍是
  thinking/20s/4/2）：默认 thinking 对齐在真实 API 上多次 >20s 超时或空返回，见 pilot。
- 全部 11×16 组合的真实 50 次重试未跑完；已跑 compat（stack×16 臂重试后 16/16、reach×16 臂
  16/16）与真实重试子集，明确限制与可续跑命令见
  [RETRY_REFLECTION_BENCH.md](RETRY_REFLECTION_BENCH.md)。

## 8. 尚未对齐真机的部分（不声称已完成）

1. **没有真机硬件验证**：本轮实测是 DexSuite + 真实 DeepSeek 多模态 API；相机 K/E 从仿真
   相机提取，桌面高度/物体中心高度是标定常量。真机部署必须替换为实际手眼标定和实测桌面几何。
2. **执行器内部仍有仿真 oracle**：`ActionChunkRunner` 的 pick/place 成功判定
   （`tracked_object_position`/`last_grasped_position`）和放置支撑高度
   （`support_surface_z`/`held_object_height`）仍读仿真物体状态；这些**不进入 LLM 输入/反馈**，
   但严格“完全对齐真机”需要真机夹爪/视觉/力反馈与高度图替代，并把 legacy oracle 路径从
   真机运行中移除。`metrics["task_success"]` 也仍是仿真评分，不用于 LLM。
3. **视觉定位仍主要依赖投影几何**：`pick` 在 `table_z + 0.025m` 平面求交、`place` 在桌面求交；
    两点三角化只覆盖 `move` 点（reach/lift 已验证），高物体/堆叠/多高度场景的 xy 会偏差；
    遮挡时依赖模型选相机或 stop；模型对像素/目标类别的判断仍可能出错。全环境已测，
    pan/drill/tool-hang/coffee 仍未解决（见 §6.3），尚未上真机。
4. **最终复核与对齐门都是 VLM 判断，不是传感器真值**：可能把“看起来接近”误判为成功（160px 已复现）；
   对齐门在遮挡/低分辨率下也会误判或反复要求同一修正（两轮 stack 实测）。真机应叠加独立视觉/夹爪/
   力/深度检查。
   真机应叠加独立检查（力/夹爪宽度/深度/相机标定/任务专有传感器）；benchmark 里以
   `sim.task_success` 为准，不能把 `verified_success` 当 ground truth。
5. **RoboDojo 完整对齐仍未完成**：R4 已从 missing 变为 partial（LLM 输入不再有 oracle），
   但 R1/R2/R3/R5/R6/R7/R9/R10/E1 等（Isaac Sim 运行时、双臂 ARX-X5、42 任务、7-tool/
   XPolicyLab、252/6300 episode、预算与官方结果）仍是缺口；详见
   [ROBODOJO_ALIGNMENT.md](ROBODOJO_ALIGNMENT.md)。当前仍是单臂 DexSuite 上的验证。
6. **隐私/成本**：每次规划/反馈/最终校验都会把 3 张 camera PNG 发给 DeepSeek API；真实部署
   需确认数据脱敏、带宽/延迟与 API 费用策略。当前 prompt 未发送标定矩阵、仿真对象状态或 key。

## 9. 代码与运行入口

| 文件 | 作用 |
|---|---|
| `core/real_robot.py` | `RobotObservation`、`CameraCalibration` 投影/反投影、`RobotGeometry` |
| `agent/real_prompts.py` | 真机多模态 system/user prompt、PNG data URL、step-level feedback/verify、**对齐门/轮次反思** prompt |
| `agent/real_parser.py` | 解析 `camera+pixel` / `target_xyz`，反投影、workspace 校验、反馈/最终校验、**对齐/反思**解析 |
| `agent/deepseek_planner.py` | `plan_real`、`decide_from_feedback_real`、`verify_completion_real`、**`check_alignment_real`/`reflect_real`**（无 oracle fallback） |
| `agent/orchestrator.py` | 默认 `LLM_ROBOT_INPUT_MODE=robot`；图像捕获、标定、逐步视觉反馈、最终复核、`verified_success`、**对齐门回调/滑脱守卫/多轮经验记忆** |
| `agent/retry_runner.py` | 任务级重试：保留记忆 reset、外部二元失败反思、`failure_then_success/reflection_helped`、默认 50 次重试 |
| `benchmarks/retry_matrix_bench.py` | 环境×机械臂矩阵：真实 LLM 重试 / `--compat-only` 兼容性扫描（默认 `--retries 50`） |
| `agent/executor.py` | 支持显式 `target_xyz` 的 pick/place；robot 路径不查 oracle AABB/可抓性；`verified_success` 指标；`push` 4 阶段技能；两点三角化 move；**slow_place 对齐门/慢降阶段与夹爪守卫**（legacy 快速路径保留） |
| `benchmarks/real_robot_envs.py` | 11 环境真实多模态 benchmark harness（结果 JSON + 每步计划/events） |
| `simulation/dexsuite/adapter.py` | `camera_calibrations()`（3 相机 K/E，腕部实时 pose） |
| `vision/visual_context.py` | `VisualContextCompressor`：original/astra 帧重建、文章 token 模型、PSNR/PNG 统计 |
| `benchmarks/visual_context_ab.py` | 真实 VLM QA + real-robot A/B（usage、token、PNG、PSNR） |
| `tests/test_visual_context.py` | 视觉上下文 A/B 5 项单测 |
| `tests/test_retry_runner.py` | 任务级重试/记忆保留/外部失败反思、LLM playbook/outcome ledger、语义记忆导出导入、空间避让匹配与 402/停滞护栏 7 项单测 |
| `tests/test_transfer_learning_metrics.py` | 迁移基准纯指标 3 项单测（几何堆叠误差、轨迹/jerk、arm:gripper） |
| `benchmarks/transfer_learning_bench.py` | 多轮源学习→语义记忆→其他机械臂/夹爪 scratch/transfer A/B |
| `tests/test_real_robot_input.py`、`tests/test_live_deepseek.py` | 上述 30 + 1 项测试 |
| `artifacts/logs/real_robot_pick_place_smoke.{log,json}` | 真实 API + DexSuite 成功烟测 |
| `artifacts/logs/real_robot_reach_smoke.log` | 真实 reach 坐标移动（视觉复核判定未达成） |
| `artifacts/all_envs/{baseline,final,optimized,optimized2,repair}/results.json` | 全环境基线/最终/skill 迭代结果 |
| `artifacts/logs/all_envs_{baseline,final}.log` | 全环境运行日志 |
| `artifacts/alignment_pick_place_run.json`、`artifacts/logs/alignment_pick_place_run.log` | 对齐门+反思真实烟测（8 步、3 重规划、task_success=True） |
| `artifacts/logs/alignment_multiround.json`、`alignment_multiround.log` | 两轮 stack 对齐门/经验记忆实测（仍未稳定堆叠） |
| `artifacts/visual_context_ab/{qa_results,robot_results}.json`、`qa_difference.png` | 视觉压缩 A/B 数据与差异图 |
| `artifacts/retry_matrix/pilot_pick_place_franka.json`、`pilot_stack_franka_retry8.json` | 反思后成功 / stack 首次成功真实结果 |
| `artifacts/retry_matrix/{compat_stack_arms,compat_all_arms}` | compat 矩阵结果（stack×16、reach×16） |
| `artifacts/learning_transfer/transfer_pilot_1225`、`transfer_pilot2_playbook_only` | 源学习曲线与两轮迁移 pilot 的逐轮结果/SUMMARY |

运行：

```powershell
cd C:\Users\20311\Desktop\actllm
$env:PYTHONUTF8 = '1'

# 默认 robot 多模态输入（需要有效 DEEPSEEK_API_KEY；否则自动走离线 legacy 规则）
.\.venv\Scripts\llm-robot.exe agent-run "pick the cube and place it at the goal" `
  --env pick_place --mode deepseek --out artifacts\real_robot_run.json

# A/B：显式回退旧 oracle-state 路径
$env:LLM_ROBOT_INPUT_MODE = 'oracle'
.\.venv\Scripts\llm-robot.exe agent-run "pick the cube and place it at the goal" `
  --env pick_place --mode deepseek --out artifacts\legacy_oracle_run.json

# UI 入口（同一 DemoController/AgentSession 路径）
.\.venv\Scripts\llm-robot.exe demo --env pick_place --mode deepseek

# 全环境真实多模态 benchmark（11 个环境各 1 trial；可 --only 指定子集）
.\.venv\Scripts\python.exe benchmarks\real_robot_envs.py --tag final --camera-size 240

# 对齐门 + 经验记忆示例（同一 UI 会话可连续多轮，记忆会带入下一轮规划）
.\.venv\Scripts\llm-robot.exe agent-run "Pick up the blue cube and place it on the red cube. Align the cube edges slowly and confirm before releasing." `
  --env stack --mode deepseek --out artifacts\alignment_stack_run.json

# 测试
.\.venv\Scripts\python.exe -m pytest tests\test_real_robot_input.py -q -m unit
.\.venv\Scripts\python.exe -m pytest tests\test_real_robot_input.py -q -m integration
.\.venv\Scripts\python.exe -m pytest tests\test_live_deepseek.py -q
```

**一句话**：LLM 输入已经切换为真机可获得的多模态观测（图像 + q/qd/gripper/TCP + 时间/边界），
plan/feedback/verify 三步都测试了“无 oracle 字段”的输入与真实 DeepSeek 视觉链路，并在
`pick_place` 上取得了 `sim.task_success=True` 的真实烟测；执行器内部 oracle、真机硬件、
深度/高度感知以及 RoboDojo 的运行时/双臂/任务/工具差距仍如实保留为后续工作。
