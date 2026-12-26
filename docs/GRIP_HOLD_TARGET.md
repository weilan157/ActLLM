# 收尾“夹一下”导致偏移：抓取后应以实测 closedness 保持，而不是持续命令 1.0（2026-12-26）

## 1. 用户日志里的现象

第 4 轮（e15bd9b 版本，最终校验仍是 `不思考`）：

- pick 成功，grasp closedness ≈ **0.57**；
- carry/对齐阶段正常；对齐门通过后进入 slow descent；
- `t=10.15 [warn] 下降前观测到夹爪 closedness=1.00`；
- `t=11.65 Monitor=[..., held_object_slipped]`，`Watcher=fail`，方块掉到蓝块旁边；
- 第二次 pick 后 closedness ≈ **0.54**，同样在下降时 `closedness=1.00`；
- 用户观察：“明明放好了，为什么最后收尾容易因为夹一下导致偏移”。

关键不是 LLM 决定“再夹一下”，而是执行器在抓取后**继续把夹爪目标设成 1.0**。

## 2. 根因（代码级）

`src/llm_robot/agent/executor.py::_phase_plan`：

- pick: `close` 阶段 `gripper=1.0`（闭合到物体挡住，实测 ~0.57）；随后
  `lift` 阶段又是 `gripper=1.0`；
- place: `carry` / `pre_descend` / `descend` 全是 `gripper=1.0`；
- 对齐修正 `align_correct` / `align_raise` 也给 `gripper=1.0`。

`_begin_phase` 每个阶段都执行 `_grip_target = phase.gripper`，于是：
**夹到 0.57 后每一阶段都重新命令 1.0**。位置伺服继续向内挤，方块在搬运/对齐/下降时
closedness 从 0.57→0.63→…→1.00；方块被挤偏或在下降中滑出（monitor 的
`held_object_slipped` 这次是真实发生在**释放前**的 closedness 变化，不只是 step-end 假滑脱）。

这解释了“已经对齐好了，最后收尾却偏了”：不是对齐误差，是抓取保持阶段持续加力。

## 3. 修复：保持实测抓取 closedness + 相对夹持余量

在 `ActionChunkRunner` 增加 `_hold_grip_target`：

1. pick 的 `close` 阶段结束时（`_finish_phase`）记录
   `_hold_grip_target = obs.gripper + HOLD_SQUEEZE_MARGIN`（`0.12`；例如实测 0.57 →
   0.69），并立即把 `_grip_target` 设为该值；
2. `_effective_grip_target(phase)`：
   - 当前步骤为 `pick`/`place`，且阶段请求 `gripper >= 0.99`，而 `_hold_grip_target` 存在
     → 返回 hold target（实测 0.57 + 0.12 = 0.69），**不再重新命令 1.0**；
   - `push` 等其它步骤仍按原 `gripper=1.0`（推物需要闭合）；
   - `gripper <= 0.01` 的 open/approach 阶段清除 hold target；
3. 对齐修正/抬升阶段同样遵守 hold target（它们仍是 holding 状态）；
4. `move`（relative raise）阶段的 `gripper=None`，不清空 `_grip_target`，保持 hold；
5. `open` 结束/开始清空 `_hold_grip_target`；`start()` 重置为 None。

只改**夹爪保持指令**；不动对齐/空间记忆/历史图/最终校验策略。没有坐标/视角硬编码。

## 4. 预期

- 抓取后 closedness 应稳定在实测值加小余量附近（如 0.57→约 0.69），而不是 0.57→0.63→1.00；
- 松开前不应因执行器继续加力而滑脱；`held_object_slipped` 不再把“正常释放”当滑脱
  （monitor step-end `expected_holding=False` 的修正见 `FINAL_VERIFY_THINKING.md` §3.4）；
- 若抓取本身太浅（closedness 接近 1.0），仍会在 pick/lift 时被识别。

## 5. 测试

- `test_place_phase_plan_has_slow_alignment_and_settle_stages` 追加：
  - `place` 阶段请求 `gripper=1.0` + hold target 0.57 → 有效目标 0.57；
  - `push` 阶段仍为 1.0；
  - open 为 0.0。
- `_hold_grip_command(0.57) ≈ 0.69`（相对实测 + 0.12 余量）。
- 真实/scripted controller 测试确认抓取/搬运/释放流程仍通过（见全量结果）。
- 真实探针 `previmg_probe6`（**精确 hold 实测值**）：两次都在搬运/对齐阶段 closedness
  0.61→0.66 滑脱，说明“完全不夹”会失去夹持力；因此加 `HOLD_SQUEEZE_MARGIN=0.12`。
  `previmg_probe7` 为加余量后的验证（见 `artifacts/logs/previmg_probe7.log`）。
- `artifacts/learning_transfer/previmg_probe6/` 保留为“只 hold 实测值不够”的证据。

## 7. previmg_probe7（+0.12 相对夹持余量，2 轮真实 source）

- round1：8 steps、replans 3、align_corr 3、xy 59.13mm；在 alignment correction 期间
  closedness 0.64→0.78、零接触力，方块滑出；仍失败。
- **round2：成功**（2 steps、replans 0、align_corr 1、xy 5.33mm、z -0.29mm，
  `verified=True`）。日志：
  - `下降前观测到夹爪 closedness=0.63`（不再从 0.57 一路到 1.00）；
  - `最终校验裁决: 思考模式 VLM=一致，且确定性证据无冲突（step/Watcher/monitor）`。
  - 说明 hold 实测+余量使抓取在搬运/对齐/下降期间保持稳定，收尾不再“夹一下→closedness 1.0→偏移”。
- 但 round2 reflection 仍把 `object_disappeared(held object)`（正常释放记录）视为 lucky 线索 →
  `clean_success=False`/playbook revise；这是 reflection monitor 标签口径的保守问题，
  不影响最终 verified=True。后续可把 `object_disappeared` 从 reflection 的强滑脱告警中移除
  （`held_object_slipped`/`gripper_empty_while_holding` 才是滑脱），但本轮未改。
- 结论：**+0.12 余量比 1.0 持续夹紧和精确 hold 都更好**（round2 2 步成功）；
  仍有 1/2 轮在 alignment correction 时滑出，抓取裕度/对齐速度还可继续优化。

## 6. 重要：本轮日志仍是非思考最终校验

用户本轮日志的最终校验是 `[deepseek/deepseek-flash·不思考]`——这是 `e15bd9b` 的旧进程；
`8c4ae62` 才把最终校验改成思考模式。需要**完全重启 UI 进程**（不是只点“重置环境”）后，
才会同时加载：
- 思考模式最终校验 + 确定性 step outcome 否决（8c4ae62）；
- 本轮抓取 closedness 保持修复。

否则会继续看到旧行为（不思考 + 收尾 closedness 1.0）。
