# 上一轮多视角图像输入实验（Previous-round multi-view images）

## 0. 基线

- 稳定基线 tag：`v0.1.0-spatial-memory`
  - tag 指向 `471d9c4`（`revert: restore validated 7644c32 baseline`）；
  - 工作树内容与 `7644c32` 完全一致。
- 本实验在 **该基线之上**只增加“上一轮多视角图像输入”，不重新加入后来被回退的
  软避让/收敛断路器/1-1 预算等改动，也**不硬编码**视角名、坐标、阈值或动作配方。

## 1. 目的

用户希望模型在做下一轮规划时能看到**前一轮发送过的多视角画面**，利用“当前视角 vs 上一轮视角”
的视觉对照改进对 3-D 场景（物体位置、位移、滑脱、遮挡、相机覆盖）的理解。

之前每轮只发送**当前**的 wrist/front/overhead 图像；`history` 只保留文字，之前的图像没有进入下一轮
输入。此实验只改输入层：把上一轮实际发出过的多视角帧重新作为带标签的历史图像附在下一轮
plan prompt 中，由 LLM 自行决定是否/如何使用，不新增任何规则链。

## 2. 具体输入设计（无硬编码）

### 2.1 保存哪些帧
在每轮结束时，控制器保存该轮**实际发送过**的两组多视角帧（经视觉上下文处理后的图像）：

- `start`：该轮开始时发给 plan 的 observation 的全部相机帧；
- `end`：该轮结束时发给反射/最终校验的 observation 的全部相机帧；
- `round`：轮次号。

相机列表完全取自 observation 本身（不假设 wrist/front/overhead 一定存在，也不硬编码数量）。

### 2.2 下一轮 plan prompt 中如何呈现
以当前轮 plan 为例，消息中图像顺序固定为：

1. **当前** observation 的全部相机帧（标签 `Camera image: <name>`）；
2. `PREVIOUS ROUND — start of the previous round (its initial plan views)` 的该轮所有相机帧
   （标签 `PREVIOUS ROUND camera image: <name>`）；
3. `PREVIOUS ROUND — end of the previous round (its last observation views)` 的该轮所有相机帧；
4. 计划指令 / 学习记忆等文本。

前缀说明明确：

- `PREVIOUS ROUND MULTI-VIEW IMAGES from round N — HISTORICAL CONTEXT ONLY, NOT THE CURRENT STATE`
- **当前**图像是唯一权威；上一轮图像只用于对照（3-D 理解、物体身份、变化判断），
  不能直接拷贝旧像素/坐标，除非它们与当前图像仍一致。

prompt **没有**“必须比较”“如果上一轮 X 则 Y”之类的硬编码规则；模型自行决定如何使用。
`history` 里的文字规则/`SPATIAL MEMORY`/`avoid_actions` 保持基线行为不变。

### 2.3 生命周期
- 仅下一轮 **plan** 调用附带上一轮帧（首轮无上一轮帧，prompt 与基线完全相同）。
- 同一场景/seed 的 `reset(keep_memory=True)` 保留上一轮帧；换 seed 或普通 reset/切换环境清空。
- 每轮结束覆盖为刚结束那轮的 `start/end` 帧。
- 上一轮帧**不进入** `export_memory()`，不参与跨构型迁移，不当作当前状态或 oracle。
- `previous_round_images` 在内存中保存像素数组；不写入磁盘/不发给外部服务以外的通道
  （仅随 prompt 发给已配置的 LLM 端点）。

### 2.4 成本
若当前有 N 个相机，下一轮 plan 的图像从 N 张变为 3N 张（N=3 时 3→9 张）。
这是有意的输入实验；长跑成本会上升。若效果不好或不值得，可直接 `git checkout v0.1.0-spatial-memory`
（或仅 revert 本实验提交）回到基线。

### 2.5 必要的最小修复：避让从硬失败改为软约束

第一次真实 2 轮探针（`previmg_probe1`）在第 1 轮失败后，第 2 轮 **还没执行 plan 就崩了**：

```
round 2: verified=None steps=0
RuntimeError: real-robot vision planning failed: ValueError:
plan repeats an action that already failed in the previous round ...
```

原因：`v0.1.0-spatial-memory` 基线中的 `avoid_actions` 校验是硬失败——LLM 3 次修复仍重复
上一轮失败动作时 `plan_real` 抛 `ValueError`，UI/benchmark 的 retry 启动失败并停止。
这样上一轮多视图输入根本没有机会进入第 2 轮 plan。

为让本实验可运行，**仅 cherry-pick `bd9fff0` 中的软避让行为**：

- `plan_real` 在最后一次尝试时，若 JSON 已解析成功、剩余冲突只是
  `repeats an action that already failed` 或 `spatial anchor conflict`，则接受该计划继续执行
  （设置 `validation_warnings`），不再抛错；
- 真正的硬校验（工作空间、双视角不一致、JSON 解析失败）仍照常抛错；
- **没有**恢复 `bd9fff0` 的残差收敛断路器，也**没有**恢复 `246d2e4` 的 15mm 过冲豁免/
  hover 锚点/预算改动；对齐与几何策略保持 `7644c32` 基线。

对应回归测试：`test_plan_real_repairs_rejected_single_view_plan` 增加“连续 3 次都返回被禁
动作 → 仍返回 plan、不抛异常、calls==3”。

## 3. 代码位置

- `src/llm_robot/agent/real_prompts.py`
  - `_frame_image_parts()`：统一把任意相机帧映射编码为图文 part；
  - `_previous_round_image_parts()`：把 `previous_round_images` 渲染为带 `PREVIOUS ROUND` 标签的
    历史图像块（start/end 两组，标签与说明明确“非当前”）；
  - `build_real_plan_messages(..., previous_round_images=None)`：保持当前图在前，再插入历史帧，
    最后是计划指令文本。
- `src/llm_robot/agent/deepseek_planner.py`
  - `plan_real(..., previous_round_images=None)` 透传到 prompt builder。
- `src/llm_robot/agent/orchestrator.py`
  - `previous_round_images` / `previous_round_seed` / `_current_round_start_images` 状态；
  - `_plan_from_real_inputs`：保存本轮 start 帧并把上一轮帧传给 planner；
  - `_remember_round_images`：每轮反思时保存 start/end 帧；
  - `reset(keep_memory=True)` 同 seed 保留、换 seed 清空。

## 4. 测试

- `test_plan_prompt_has_images_and_joint_state_but_no_oracle`：无历史时仍是 3 张当前图；带
  `previous_round_images` 时当前 3 + 历史 start/end 各 3 = 9 张；断言标签、顺序（当前图在
  PREVIOUS 之前）、历史上下文说明；不硬编码任何视角/目标。
- `test_plan_real_sends_images_and_returns_grounded_plan`：real planner 透传后，plan 请求为 9 张图
  并含上一轮 round 4 标题。
- `test_every_round_reflects_and_refines_skill_even_on_success`：真实 controller 两轮集成路径：
  第 2 轮 plan 带的图像数 = 第 1 轮 ×3（当前 + 上一轮 start + 上一轮 end），含 round 1 的
  start/end 标签；`reset(keep_memory=True)` 同 seed 保留上一轮帧，`seed=123` 清空。
- 全量：**414 项；411 passed / 3 个已知 OpenGL 清理 flake**（`test_real_mode_controller_with_scripted_vision_client / test_failed_step_reports_detailed_process_and_skill_refinement / test_llm_raise_then_release_decision_is_executed`，
  单独重跑 85.97s 通过）；覆盖率 **79.65%**（13704 statements）；耗时 546.85s；
  日志 `artifacts/logs/pytest-llmowned-repair2-final.log`。

## 5. 真实实验建议（A/B）

1. `git checkout v0.1.0-spatial-memory` 作为无上一轮图像基线；本实验提交为 with-previous-images。
2. 同一 arm/gripper/seed、同一任务，各跑多轮重试（相同 `.env`、相同预算）。
3. 观察：
   - 第 2 轮 plan 是否引用上一轮图像（例如“上一轮结束时红块在蓝块旁 / 上一轮 wrist 与 front 的
     遮挡关系”），是否更少重复旧错误；
   - 首次成功轮次、成功/失败轮次、steps/replans/corrections/sim time、滑脱/错位等；
   - 是否出现把历史图当当前图、重复旧像素、视角混淆等副作用；
   - API 图像 token/耗时增量。
4. 若效果不好：直接回退到 tag；不继续叠加硬规则。

## 6. 本轮真实探针记录（2 轮 source，stack/franka+robotiq，seed 0）

- `previmg_probe1`：第 1 轮失败；第 2 轮在 plan 前因基线硬避让 `ValueError` 崩溃
  （`verified=None, steps=0`）。见 §2.5；随后仅 cherry-pick 软避让。
- `previmg_probe2`（软避让后）：两轮都跑完（round1 xy 52.74mm，round2 xy 99.18mm），但都未叠成；
  说明“能跑”不等于成功率提升。
- `previmg_probe3`：**round1 成功**（3 steps，replans 1，align_corr 2，xy 5.97mm）；
  **round2 成功**（3 steps，replans 1，align_corr 1，xy 11.39mm）。
  round2 日志明确记录：
  `上一轮多视角历史图像已附入本轮 plan 输入：round 1 start=['front','overhead','wrist'] end=['front','overhead','wrist']（仅作历史对照，当前图优先）`。
  round2 plan 文本以 “Scene is reset: red, blue and green cubes are back on the table…” 开头，
  然后重新给当前 wrist+overhead 的目标（没有把旧像素当当前值）。
- 结论：**输入链路已真实生效，且这轮两轮都成功；但这不是严格 A/B**（同一模型/seed 有随机性，
  且 round1 本身也成功了），不能据此断言“3D 理解提升”。需要同 seed 多轮 A/B 看首次成功轮次、
  clean_success、steps/replans/corrections 与旧图误用率。
- 产物：`artifacts/learning_transfer/previmg_probe{1,2,3}/results.json`、
  `artifacts/logs/previmg_probe{1,2,3}.log`。
