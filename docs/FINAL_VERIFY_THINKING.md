# 最终校验误判修复：思考模式 + 确定性证据裁决（2026-12-26）

> **2026-12-27 更新（按用户要求，已由 [LLM_OWNED_PIPELINE.md](LLM_OWNED_PIPELINE.md) 取代）：**
> 最终裁决现在**完全由 LLM（思考模式 + 提示词证据）决定**：`_final_verify_conflicts` 与
> `DETERMINISTIC FINAL VERIFY OVERRIDE` 已移除；确定性 step/Watcher/monitor 证据仍作为 **verify prompt
> 的信息**传入，但不再由控制器硬编码否决。过程内 `skill_refinement` 提炼也已移除（只在轮末 reflection）。
> 本文以下保留的是 12-26 当时的设计与探针记录，供历史对照。

## 1. 用户截图/日志里的误判

用户截图（`stack`、第 2 轮）显示：

- 顶部状态：`完成 ✓ steps=1/2 chunks=20 t=11.50s`
- 日志：`Watcher=fail`、`steps=1/2`、`t=10.00 closedness=1.00`（下降前夹爪已完全闭合）、
  `t=11.50 Monitor=[..., object_disappeared, held_object_slipped]`；
- 最终 VLM（`deepseek-flash·不思考`）却说 **`一致`**：“red cube rests directly on the blue
  cube's top face…front view shows red stacked on blue”。

把截图放大核对（`artifacts/logs/front_zoom.png`、`wrist_zoom.png`）：

- 前视图：红块在蓝块**后方**，两块都在桌面；红块更高只是更远（透视）。
- 腕部视图：**蓝块顶面完整可见**，没有被红块遮住；红块在蓝块后/下方。
- 因此这轮实际上**没有叠成**，最终 VLM 是 false positive；确定性 Watcher/step 结果才是对的。

## 2. 根因

1. **最终校验默认非思考**：`verify_completion_real` 用的是 `_robot_llm_settings()`（默认
   `LLM_ROBOT_THINKING=0`），日志显示 `deepseek-flash·不思考`。近距离 wrist 图的遮挡/透视
   很容易被读成“叠放”，VLM 又带着任务先验。
2. **最终校验缺少确定性证据**：`_real_plan_trace()` 对 pick/place/push 一律写
   `executed; physical result must be judged from the images`，不明确写 `step outcome_success=false`
   / `Watcher=fail` / `held_object_slipped`；最终校验 prompt 没有 3-D 支撑/遮挡检查清单。
3. **任务完成只看 VLM `verified_success`**：`AgentSession._finish_run` 中
   `succeeded = sim_success or (verified is True and not failed_reason and not aborted)`，
   所以 `Watcher=fail`、`steps=1/2`、monitor slip 都被 VLM 的 `一致` 覆盖，UI 显示 `完成 ✓`，
   与 `steps=1/2` 同时出现。
4. 学习层（reflection）其实已识别到 slip：`clean_success=False`、经验沉淀写“lucky recovery”，
   playbook=`revise`；但最终状态与 UI 已被错误置为完成。

## 3. 修复内容（只改最终校验裁决，不动对齐/空间记忆/历史图策略）

### 3.1 最终校验用思考模式
新增 `DexSuitePlanner._robot_verify_llm_settings()`，`verify_completion_real` 改用它：

- 默认 `thinking=True`，`max_tokens>=4096`，`timeout_s>=60`（基础 `TIMEOUT_S` 若更大则用更大）；
- `LLM_ROBOT_VERIFY_THINKING=0` 可显式关闭（兼容旧行为）；
- `LLM_ROBOT_VERIFY_TIMEOUT_S` 可调超时（默认 60s）；
- 只在最终校验使用思考模式；普通规划/逐步反馈的设置不变。
- 本地 `.env` 已加 `LLM_ROBOT_VERIFY_THINKING=1`、`LLM_ROBOT_VERIFY_TIMEOUT_S=60`；
  `.env.example` 已文档化。

### 3.2 最终校验 prompt 带确定性证据 + 3-D 裁决规则
`build_real_verify_messages(..., deterministic_evidence=...)` 追加：

- `last skill`：类型、`outcome_success`、原因；
- `Watcher verdict` / `evidence`；
- `Monitor events`（事件种类/详情）；
- `steps_succeeded / steps`。

并明确要求（**先区分可靠/不可靠证据**）：

- **PRIMARY 信号**：最后 pick/place/push 的 `outcome_success`。若为 false，
  executor 的物理放置检查判失败 → 返回 `aligned=false`，即使近距离图看起来重叠；
  “滑脱后碰巧成堆”是 **LUCKY/PARTIAL**，不是干净成功；
- **Watcher 仅辅助**，不能单独否决：当 LLM 的 `target_xyz.z` 是 base/table 像素而非顶面高度时
  `verify_place` 会 false-fail（已用 probe4 验证：4/4 步成功仍 Watcher fail）；
- **Monitor 注意**：`object_moved` / `object_disappeared` / step-end `held_object_slipped`
  可能是**正常释放**的记录（夹爪打开后物体离开 held 状态）。只有
  `gripper_empty_while_holding`（夹爪仍闭合却空）或下降前 closedness 已接近 1.0 才是滑脱信号；
  不能仅凭 Watcher=fail 或 step-end held_object_slipped 判失败；
- 叠放必须验证 **3-D 支撑**：目标顶面要被上层方块底面遮住；**两个方块顶面都可见**、
  或一个在另一个后面/下面 → 不是堆叠；前视图屏幕位置更高可能只是更远，不是 z 更高；
- 主 step outcome 与视觉不一致 → 返回 `success=false`；否则按真实 3-D 支撑判断。

### 3.3 控制器确定性否决（VLM 不能单独把失败判成成功）
新增 `DemoController._final_verify_conflicts(step, outcome, watcher, monitor_events)`：
若最后一步为 pick/place/push，且存在任一：

- `outcome.success == False`（`place 步骤判失败`；用户截图里即 `steps=1/2`）；
- monitor 出现 `gripper_empty_while_holding`（**不是** step-end `held_object_slipped`，
  后者是正常释放也会发的记录；`Watcher=fail` 也不单独否决）；

则即使 VLM 返回 `aligned=true`，控制器强制：

- `decision.success = False`；
- reason 写明 `DETERMINISTIC FINAL VERIFY OVERRIDE: …`，并附带 VLM 原 reason；
- `runner.failed_reason` 记录冲突；`verified_success=False`；
- 日志 `[warn] 最终校验裁决: VLM=一致，但确定性证据冲突 → 判未完成（lucky/partial），进入失败反思/重试: …`。

例外：若模拟器独立的 `sim.task_success` 已确认真实终态达成（如 scripted 测试/某些终态正确场景），
step-level 失败不否决 VLM 的 success；真实无此 flag 的后端（硬件）仍由确定性冲突兜底。
用户截图场景 `sim.task_success=False` → 会触发否决。

正常的最终成功（无冲突）会记录
`[learn] 最终校验裁决: 思考模式 VLM=一致，且确定性证据无冲突（step/Watcher/monitor）`。

### 3.4 修复 monitor 的释放假滑脱
`_on_step_finish_real` 在步骤完成（`place` 已开爪释放）时调用 `_monitor_scene` 曾传
`expected_holding=True`，导致**每次正常释放都报 `held_object_slipped`**（probe3 两轮干净成功、
probe4 round2 4/4 步成功也都有），既污染 reflection 的 `clean_success`，也误导最终校验。
现在 step-end 采样改为 `expected_holding=False`；释放前的对齐门/悬停采样仍为
`expected_holding=True`（`check_alignment_real` 内），可在提前滑脱时报警。

## 4. 测试

- `test_alignment_gate_runs_in_thinking_mode_by_default`：补充断言
  `_robot_verify_llm_settings()` 默认 `thinking=True`、`max_tokens>=4096`、`timeout>=60`；
  `LLM_ROBOT_VERIFY_THINKING=0` 可关。
- `test_feedback_and_verify_prompts_use_fresh_images`：
  - verify prompt 含 `DETERMINISTIC EXECUTION EVIDENCE`、`Watcher verdict: fail`、
    `held_object_slipped`、`steps_succeeded=1/2`、`LUCKY/PARTIAL`、`return aligned=false`、
    3-D 顶面/遮挡规则，且不含 `task_success`；
  - prompt 明确 Watcher 仅辅助、step-end `held_object_slipped` 可能是正常释放；
  - `_final_verify_conflicts`：失败 step outcome → 冲突；`gripper_empty_while_holding` →
    冲突；**仅 Watcher=fail + step-end held_object_slipped + object_moved/object_disappeared
    不冲突**；clean pass 返回空；
  - `verify_completion_real` 在基础 `thinking=False` 时仍使用 thinking verify settings（工厂捕获）。
- `test_failed_step_reports_detailed_process_and_skill_refinement` 追加第二个 scripted 场景：
  place 对齐失败（outcome false、Watcher fail）但 VLM 返回 `aligned=True` →
  控制器强制 `verified_success=False`、`failed_reason` 含 `DETERMINISTIC FINAL VERIFY OVERRIDE`、
  verify prompt 含确定性证据；旧场景保持通过。
- 全量：**414 项；411 passed / 3 个 OpenGL 渲染/清理 flake**
  （`test_real_mode_controller_with_scripted_vision_client / test_failed_step_reports_detailed_process_and_skill_refinement / test_llm_raise_then_release_decision_is_executed`，单独重跑 85.97s 通过）；
  覆盖率 **79.65%**（13704 statements）；耗时 546.85s；
  日志 `artifacts/logs/pytest-llmowned-repair2-final.log`。
- 现在恒常 step 失败但 `sim.task_success=True` 的 scripted 成功测试不否决（sim flag 确认终态）；
  用户场景 `sim.task_success=False` 仍否决。

## 5. 预期与未做

- 最终 VLM 思考模式 + 显式 3-D 规则应减少“红块在蓝块后面却被看成叠上”的 false positive；
  即使它仍误判，确定性 **step outcome=false**（或 `gripper_empty_while_holding`）会否决并把
  轮次交回反思/重试，不再显示 `完成 ✓`。
- 代价：**只在最终校验**增加思考 token/延迟（默认 60s 超时）；规划和逐步反馈不变。
- 这是“干净成功”的裁决：滑脱后碰巧落对位置会判失败并重试（符合用户要求：不要误判成功）。
- 尚未用用户截图同一 seed 重跑验证；逻辑由 scripted 集成 + 单元测试覆盖。

## 6. 真实探针与一次过杀修正（previmg_probe4 / probe5）

### 6.1 probe4：旧确定性证据过杀（发现 monitor 假滑脱）

初版把 Watcher=fail、step-end `held_object_slipped` 都当确定性冲突并传给最终校验，probe4：

- round 1：8 steps、replans 3、align_corr 1、xy 16.75mm；失败。
- round 2：4 steps、replans 1、align_corr 1、**`steps_succeeded=4/4`、xy 4.45mm、
  sim `stack_success=True`**；本应是成功，但旧证据里的 `Watcher=fail` + step-end
  `held_object_slipped` 让思考模式最终校验返回 `verified=False` → **误杀干净成功**。
- 复查发现：正常释放后 step-end 采样时 `expected_holding=True` **总是**产生
  `held_object_slipped`（probe3 两轮干净成功也有）；Watcher 因 `target_xyz.z` 是 base 像素可
  false-fail。→ 修正见 §3.2–3.4：只把 **step outcome=false** / `gripper_empty_while_holding`
  作为否决；Watcher/held_object_slipped 降级为辅助；step-end expected_holding=False。

### 6.2 probe5：修正后重跑
- round 1：5 steps、replans 2、align_corr 0、xy 67.44mm；未叠成，`verified=False`。
- round 2：3 steps、replans 2、align_corr 0、xy 81.74mm；未叠成，`verified=False`。
- 这轮两轮都失败，**没有出现干净成功场景**，所以主要验证了：思考模式最终校验正常返回、
  不会把未叠成误判为成功；干净成功（probe4 round2 那种 4/4 步 + sim success）的接受路径由
  scripted 集成测试 + monitor 修正覆盖，未在本轮真实 probe 中重现。
- 产物：`artifacts/learning_transfer/previmg_probe5/results.json`、`artifacts/logs/previmg_probe5.log`。

### 6.3 代价
最终校验思考模式明显增加延迟（默认超时 60s；两轮探针总耗时较此前上升）。可按需设
`LLM_ROBOT_VERIFY_TIMEOUT_S` 或 `LLM_ROBOT_VERIFY_THINKING=0` 回退；规划/逐步反馈不变。
