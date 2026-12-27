# LLM-owned pipeline：UI 思考模式开关、轮末统一学习、提示词-only 检查（2026-12-27）

> **2026-12-27 后续（以 [PROMPT_ONLY_NO_HARD_CHECKS.md](PROMPT_ONLY_NO_HARD_CHECKS.md) 为准）：**
> 用户进一步要求“不要任何硬校验/硬编码，全部改成提示词”。默认 `LLM_ROBOT_PROMPT_ONLY=1` 现已撤掉
> 本文 §3 里保留的 workspace 校验、release interlock、alignment 预算/几何否决、Watcher/Monitor、
> 硬 replan/停滞上限等全部语义校验，改为 prompt 自检；旧严格层仅 `LLM_ROBOT_PROMPT_ONLY=0` 作
> legacy 回归对照。下文保留为思考开关/轮末学习与演进记录。

根据用户要求：中间监督/执行过程的思考模式在界面可选；一个任务过程中不打断去提炼经验，全部放到任务
结束后的 reflection；规划→执行→检查都由 LLM 通过提示词处理，不再用硬编码规则替代 LLM 裁决。

## 1. UI 思考模式开关

`src/llm_robot/ui/window.py` 新增一行“思考模式：”四个复选框：

| 复选框 | 环境变量 | 影响哪些调用 |
|---|---|---|
| **规划/反思** | `LLM_ROBOT_THINKING` | plan_real / onboarding / reflection / motion proposal |
| **过程监督** | `LLM_ROBOT_FEEDBACK_THINKING` | 逐技能状态反馈/重规划、motion proposal |
| **对齐门** | `LLM_ROBOT_ALIGN_THINKING` | 预放置悬停对齐门（思考失败会自动非思考重试一次） |
| **最终校验** | `LLM_ROBOT_VERIFY_THINKING` | final verification |

- 窗口启动时状态取自当前 env；点选后**立即写入 os.environ**，下一次 LLM 调用即生效（不用重启）；
- 运行/规划/暂停中复选框禁用，空闲时可选；
- `LLM_ROBOT_FEEDBACK_THINKING` 新增；`_robot_feedback_llm_settings()` 独立于规划/验证设置：
  未设置该 env 时沿用原 supervisor tier（默认非思考）；为 1 时 thinking=True、max_tokens>=4096、
  timeout>=60s（`LLM_ROBOT_FEEDBACK_TIMEOUT_S` 可覆盖）；
- `.env` 本地：`PLAN=0`、`PROCESS=0/ALIGN=0`、`VERIFY=1`；`.env.example` 同步文档化；
- UI 测试：`tests/_ui_window_suite.py::test_window_thinking_mode_checkboxes_set_env` 覆盖三个开关与 env 联动。

## 2. 过程中不提炼任何经验；全部放到轮末 reflection

### 之前的问题
- 每个技能结束的 feedback 调用都要求 `skill_refinement`；`_on_step_finish_real` 对每次
  feedback/final verify 的 decision 都调用 `_record_skill_refinement(decision)`；
- 日志在一个任务中途不断出现 `[learn] 精炼技能[pick] / [learn] 精炼技能[place]`，多次打断执行；
- final verify 也要求/记录 `skill_refinement`，与轮末 reflection 重复。

### 现在
- `REAL_FEEDBACK_SUFFIX` / `REAL_VERIFY_SUFFIX` 的 JSON schema 只保留当前判定与即时修正步骤：
  `{"success"/"aligned": ..., "reason": ..., "steps": [...]}`；**不再请求 `skill_refinement`**；
- prompt 明确：`Do NOT distil or record any long-term lesson / skill_refinement / reusable experience here`
  — 执行期间只判定当前步骤、给即时纠正步骤；全部提炼放到轮末 reflection；
- 控制器不再对 feedback/final-verify 的 decision 调用 `_record_skill_refinement`，
  **只保留** `_reflect_after_round` 里对 `refined_skill` 的记录（`source="reflection"`）；
- `lessons`、`playbook`、`common_skills`、`abstract_principles`、`spatial_memory`、skill_memory、
  scene_memory 仍然只在轮末 reflection 更新；
- 过程日志中不再出现 `[learn] 精炼技能...`；只有这一轮所有步骤执行完并进入 reflection 后才有
  `[learn]` 输出；
- 旧 parser 仍可接受带 `skill_refinement` 的回复（兼容），但过程中会被忽略，不写入学习记忆。

## 3. 规划→执行→检查全部 LLM 提示词裁决（移除硬编码裁决）

### 3.1 最终校验：只保留提示词证据，不再控制器否决
- 移除 `DemoController._final_verify_conflicts` 与 `DETERMINISTIC FINAL VERIFY OVERRIDE` 逻辑；
  `verified_success = bool(decision.success)` 完全由 LLM 最终校验决定；
- 保留并继续传给 LLM 的**信息**（只作提示词证据）：
  - last skill 的 `outcome_success` / reason；
  - Watcher verdict；
  - monitor 事件；
  - `steps_succeeded/steps`；
  - 3-D 支撑/遮挡规则（两顶面都可见/方块在后方→不是堆叠；step outcome=false 等是强证据）；
- 思考模式（最终校验）仍默认开启、UI 可切换——这是 LLM 裁决的输入质量保障；
- 故意不再用硬编码 `sim.task_success`/step outcome 覆盖 LLM 的最终 `success`；
  `AgentSession._finish_run` 在 real-mode 下只用 LLM `verified_success` 判定完成
  （模拟器 `task_success` 仅在 legacy/rules 模式作 fallback），不再出现“LLM 说未完成但 sim flag 显示完成”。

### 3.2 规划：avoid_actions / spatial_memory 仅作提示词
- 移除 `deepseek_planner._plan_repeats_avoided`、`_spatial_anchor_conflict` 及其硬拒绝/软回退；
  规划循环不再因为“重复失败动作/空间锚点冲突”额外修复或抛错；
- `FAILED ACTIONS TO AVOID` 与 `SPATIAL MEMORY` 仍在 plan prompt 中作为 LLM 自己的记忆与提示；
  prompt 写明 “guidance only, not a hard filter / no deterministic plan check will block or rewrite it”；
- 解析器仍保留输入安全校验（workspace bounds、像素格式、双视角一致性等）——这些是格式/安全约束，
  不替代 LLM 规划决策；释放互锁、速度/行程/碰撞/超时等底层安全限制也不变。

### 3.3 中间反馈/对齐
- 逐技能 feedback 与 alignment gate 本来就是 LLM 决定 `success` / `steps` / `action`；
  思考模式现在由 UI “过程监督”/“对齐门”两个独立开关控制（对齐门默认关，避免 thinking 空响应
  连续把 gate 打成 unavailable）；
- feedback 不再附带经验提炼；对齐门的几何 residual/预算仍作为信息与安全上限，不替代 LLM 的
  release/correct/raise/abort 决策。

## 4. 测试更新

- `test_retry_runner.py`：`test_spatial_avoid_matcher_and_retry_loop_guards` 改为**提示词-only**断言
  （spatial/avoid 文本存在，不再调用已删除的 helper）；402/停滞停止仍测试；
- `test_real_robot_input.py::test_plan_real_repairs_rejected_single_view_plan`：带 avoid_actions 的
  同一计划现在 **1 次调用直接接受**（不再 3 次强制修复/硬拒绝）；断言 prompt 含
  `FAILED ACTIONS TO AVOID` 与 `guidance only, not a hard filter`；
- `test_feedback_and_verify_prompts_use_fresh_images`：断言 feedback/verify prompt 含
  `Do NOT distil` 且不含 `"skill_refinement"` JSON 字段；
- `test_failed_step_reports_detailed_process_and_skill_refinement`：
  - 第一场景的 refined_skill 改由 scripted **reflection** 提供；断言
    `skill_refinements[-1]["source"] == "reflection"`，feedback/verify prompt 不请求 refinement；
  - 第二场景：VLM 最终校验返回 `aligned=true` → **controller 接受**（`verified_success=True`，
    无 `DETERMINISTIC FINAL VERIFY OVERRIDE`），证明裁决已交由 LLM；verify prompt 仍带确定性证据；
- `test_alignment_gate_runs_in_thinking_mode_by_default`：追加
  `_robot_feedback_llm_settings()` 默认 off / env 开启 thinking 且 max_tokens>=4096/timeout>=60；
- UI：`test_window_thinking_mode_checkboxes_set_env` 验证四个复选框写 env 的映射。
- 全量：**417 项；414 passed / 3 个 OpenGL 渲染/清理 flake**
  （`test_real_mode_controller_with_scripted_vision_client / test_failed_step_reports_detailed_process_and_skill_refinement / test_llm_raise_then_release_decision_is_executed`，单独重跑 85.45s 通过）；
  覆盖率 **79.62%**（13882 statements）；耗时 559.47s；
  日志 `artifacts/logs/pytest-round4-stall-final.log`。

## 6. 真实探针：llmowned_probe1（1 轮 source，stack/franka+robotiq，seed 0）

- 结果：失败（8 steps、replans 3、align_corr 3、xy 27.48mm、z 42.99mm）；最终校验
  `verified=False`；无规划/JSON 错误（去掉 `skill_refinement` 要求后模型仍正常返回）。
- 事件顺序验证了“过程内不学习、全部放到任务完成”：
  - event #35 `[done] 全部技能执行完成`；
  - 之后 #36–#41 才依次出现 `[learn] 精炼技能[place]`、playbook、common_skills、
    abstract_principles、spatial_memory、经验沉淀；
  - `[done]` 之前没有任何 `[learn]` 事件（没有 per-step 精炼技能）。
- 产物：`artifacts/learning_transfer/llmowned_probe1/results.json`、`artifacts/logs/llmowned_probe1.log`。

## 7. 新日志（过程思考开启）暴露的两个基础设施问题与修复（2026-12-27）

用户新日志：pick 第一次落空 → feedback 思考模式正确诊断并给出“重抓+重放”修正；第二次 pick 成功；
place 对齐 2 次修正后，第 3 次 alignment gate 报
`DeepSeekAPIError: DeepSeek transport error: The read operation timed out`；随后 feedback 退回
`rules(fallback)`，原因是它给出的纠正步骤 `pick target_xyz=[0.6945, 0.1006, 0.0175]` 超出
workspace max x=0.65，被 `validate_real_steps` 抛错；`任务终止` 后重试，重试规划又 timeout →
`重试启动失败`；`保留 0 条技能记忆`（reflection 也没产出）。

### 7.1 纠正步骤校验失败：交给 LLM 修复，而不是直接规则失败

`decide_from_feedback_real` / `verify_completion_real` 现在共用一个
`_complete_json_with_repair(...)` 循环（最多 3 次）：

- LLM 返回的 corrective steps 若违反 workspace/步骤 schema，**把校验错误回给 LLM**，
  要求它重读当前图像、给可达点/视角，或明确返回 `success=false`/`aligned=false` + `steps=[]`；
- 不再因为一条越界修正步骤而 collapse 成 `rules(fallback)` 并终止整轮；
- workspace 安全边界仍保留（越界目标不会被执行）；这是安全约束，不是策略选择。

### 7.2 思考模式 timeout 与 reflection 兜底

- `_robot_llm_settings`：`LLM_ROBOT_THINKING=1` 时 timeout ≥ **60s**
  （`LLM_ROBOT_THINKING_TIMEOUT_S` 可调；非思考仍用 `DEEPSEEK_TIMEOUT_S`）；
- `_robot_align_llm_settings`：对齐门 thinking 时 timeout ≥ **60s**
  （不再被 30s 的 align timeout 卡死；本地 `.env` `LLM_ROBOT_ALIGN_TIMEOUT_S=60`）；
- 本地 `.env`：`DEEPSEEK_TIMEOUT_S=60`、`LLM_ROBOT_THINKING_TIMEOUT_S=60`、
  `LLM_ROBOT_ALIGN_TIMEOUT_S=60`、`LLM_ROBOT_FEEDBACK_TIMEOUT_S=60`、`LLM_ROBOT_VERIFY_TIMEOUT_S=60`；
- `reflect_real`：若 thinking reflection 超时/失败，**自动用非思考重试一次**
  （保证“轮末唯一学习点”不会因一次 timeout 变成 0 条技能记忆）；返回里带
  `fallback_reason` 供诊断；
- feedback/verify 的 timeout 仍为 thinking 时 ≥60s。

### 7.3 测试

- `test_alignment_gate_runs_in_thinking_mode_by_default` 追加 plan/reflection/align 的
  thinking timeout ≥60s 断言；
- `test_alignment_gate_has_a_bounded_timeout`：非思考保留 20s/8s 上限；thinking 为 ≥60s；
  并模拟“thinking 第一次抛 empty content”，验证对齐门自动非思考重试一次并返回 aligned=true；
- `test_plan_real_repairs_rejected_single_view_plan` 追加 feedback 修复测试：
  第一条回复含越界 pick → 修复消息包含 `failed validation`/`workspace` → 第二次回复合法
  failure + `steps=[]` → 返回 `source="deepseek"` 而非 rules fallback；共 2 次调用；
- UI：四个复选框（规划/反思、过程监督、对齐门、最终校验）分别写对应 env；过程监督不再联动对齐门；
- 全量：见 `tests/README.md` / `artifacts/logs/`。

### 7.4 过程思考探针 llmowned_probe2 与“对齐门”拆分

在开启 `LLM_ROBOT_FEEDBACK_THINKING=1` + `LLM_ROBOT_ALIGN_THINKING=1` 下跑 1 轮真实探针：

- 5 steps、replans 2、align_corr 1、xy 25.83mm；最终 `verified=False`；
- feedback thinking 正常工作（能正确诊断空抓并给出重抓+重放修正）；
- 但**对齐门 thinking 两次返回空 LLM content**（推理 token 预算/transport），
  门不可用 2 次 → 按原安全策略中止 place（物体仍夹持）；没有挂死，也正常进入轮末
  reflection 并产生 lesson/playbook/空间记忆（事件顺序 `error` 之后才 `[learn]`）。
- 因此：**“过程监督”和“对齐门”是两件不同的事**，UI 已拆成两个复选框；
  本地默认 `对齐门=0`（与原 `.env` 一致），用户可单独选择开启；
- 对齐门 thinking 的设置：timeout≥60s、max_tokens≥8192（给推理+JSON 余量）；
  若 thinking 仍失败/空响应，**自动用非思考重试一次**，避免连续两次 gate unavailable 直接中止。
- feedback/verify thinking 的 max_tokens 也提升到 8192（非思考不变）。
- 产物：`artifacts/learning_transfer/llmowned_probe2/`、`artifacts/logs/llmowned_probe2.log`。

## 5. 未做/边界

- 没有移除底层安全限制（workspace 边界、释放互锁、碰撞/超时/最大步骤等）；它们不是策略或成功判定，
  如也要全部交给 LLM，需要另议（会失去硬安全兜底）。
- 轮末 reflection 仍在每个 round 结束（包括失败轮，重试前）运行；这是重试学习所需的“任务执行完成”
  时点。若要求 **整个重试循环全部结束才提炼一次**，需要另行调整 retry/reflection 时序。
- 过程中不再有经验提炼；但每步的 feedback 仍写入 conversation（供轮末 reflection 和下一次 plan
  的文本历史使用）。
