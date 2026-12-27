# PROMPT-ONLY：不要任何硬校验/硬编码，全部改成提示词（2026-12-27）

用户明确要求：**不要任何硬校验、硬编码，全部改成提示词**。本提交把 real-LLM 执行链路默认切换为
prompt-only：所有约束/自检/停止条件写进 prompt，控制器不再用确定性规则拒绝、裁剪、修复或否决
LLM 的规划、纠正步骤、对齐动作和最终裁决。

- 开关：`LLM_ROBOT_PROMPT_ONLY=1`（**代码默认 1**；本地 `.env` 已设 1；`.env.example` 默认 1）。
- 旧严格链路仅保留作 legacy 回归对照：`LLM_ROBOT_PROMPT_ONLY=0`；
  `tests/conftest.py` 为旧测试设 0，prompt-only 专测里 monkeypatch 回 1。
- 旧文档 [LLM_OWNED_PIPELINE.md](LLM_OWNED_PIPELINE.md) §3/§7 中“保留 workspace/释放互锁/预算等
  安全限制”的说法，以本文为准：**这些硬校验现在在默认链路全部撤掉**。

## 1. 撤掉了哪些硬校验/硬编码

### 1.1 规划解析（real_parser + deepseek_planner）
`parse_real_plan_response(..., strict=False)`（prompt-only 默认）：
- **不再拒绝越界目标**：`_check_workspace` 不 raise、不 clip，`target_xyz` 原样保留；
- **不再限制 1–10 步**、不再要求非空 steps；
- **不再拒绝 push goal 太近（<1cm）**；
- 仍然必须做的只有 **结构解析/3-D 几何换算**：JSON 必须能解析；pick/place 需要 camera+pixel 或
  target_xyz；单视角 move 需要 plane_z（否则无法算出 3-D 点）。这些不是“策略校验”，是算不出坐标；
  如果结构不合法，仍用 LLM repair 提示让它修正 JSON（错误信息回给 LLM，不在代码里决定对错）。
- prompt：`PROMPT-ONLY_PLAN_ADDENDUM` 明确 “controller does NOT hard-validate your plan”，
  把 workspace bounds、1–10 步、只用支持技能、two-view/plane_z、push goal、真实物体等**全部列成
  LLM 自检清单**。

### 1.2 执行反馈/最终校验（deepseek_planner + orchestrator）
- feedback/verify 的 corrective steps 走 `strict=False`：
  - 越界 pick/move/place 不再被 `validate_real_steps` 拒绝，也不再触发“修 JSON”循环；
  - LLM 返回什么 corrective steps，控制器就执行什么（仅做坐标换算）；
- prompt：`PROMPT_ONLY_FEEDBACK_ADDENDUM`、`PROMPT_ONLY_VERIFY_ADDENDUM` 写明：
  - 没有硬校验/没有硬 replan 上限；返回的 steps 会被直接执行，越界不会被执行器拦截；
  - 必须在返回前自检 workspace / camera+pixel / schema / ≤3 corrective skills；
  - 自己决定何时 `steps=[]` + failure/aligned=false 停止；
  - verify 里没有 Watcher/Monitor/step outcome/sim task_success 等确定性裁决，LLM 是唯一检查者。

### 1.3 对齐门（executor + runtime.alignment）
`ActionChunkRunner(prompt_only=True)` 时 **完全绕过** `evaluate_alignment`：
- **不运行 release interlock**：不再检查 holding/confidence/evidence/geometry；
- **不做 geometry 投影/否决/替代**：`object_pixel`/`object_pixel2` 不参与控制器裁决；LLM 的
  `action=release` 直接进入慢速下降和打开夹爪；
- **不强制 holding=false → abort**；`holding` 只作为 LLM 自己的判断；
- **不强制 correction/raise/time/travel 预算**；LLM 的 `action=correct/raise` 直接执行；
- **不裁剪 corrections**：不再 ±0.05 m clip、不把 dz 强制清零；`raise/correct` 目标不再 clip 到
  workspace；LLM 给出什么就按什么走；
- **不再因连续 gate unavailable 硬中止**（原 `>=2` 次）；由反馈 LLM 根据状态决定。
- **几何残差只做 prompt 信息**（2026-12-27 补充，见 [ROUND4_STALL_AND_FULL_LOG.md](ROUND4_STALL_AND_FULL_LOG.md)）：
  prompt-only 仍计算 `object_pixel(s)` 的 XY residual 并写入下一次 `previous_attempts` / 日志，
  但**不调用 interlock/evaluate_alignment**、不 veto、不替换 LLM corrections；prompt 要求 LLM
  以测量 residual 为主要方向依据（腕部相机随夹爪移动，方向可能反）。
- **操作型墙钟看门狗**：`LLM_ROBOT_ROUND_WALL_BUDGET_S`（默认 300s，0 关闭）超时停止本轮进入
  reflection/retry；这是防卡死的基础设施超时，不是语义校验/成功判定。
- prompt：`REAL_ALIGN_SUFFIX` / `build_real_align_messages` 改写为 prompt-only 自检：
  “controller 不再 interlock / geometry / budget；你是唯一检查者”，并要求自己验证 XY、
  holding=false→abort、自限 ±0.05 m/约 4 次 correction/2 次 raise/0.20 m/90 s，无进展就自行
  raise/abort。

### 1.4 证据/上限（orchestrator + session）
prompt-only 下：
- **不计算/不注入 Watcher/Monitor 判定**：feedback state_line 不再有 `Watcher=.../Monitor=[...]`；
  `_failure_process` 的 watcher/monitor 列表为空；verify 不再传 `deterministic_evidence`；
- **无硬 replan 上限**（`max_replans` 不再截断 prompt-only 的 feedback steps）；
- **无 stagnation 硬停止**（连续相同失败计划不自动停；由 LLM/用户/任务级重试上限决定）；
- `retry_runner.run_with_retries` 的相同计划停滞停止同样在 prompt-only 下禁用；
- **无 gate_unavailable 硬中止**；
- 任务级 `LLM_ROBOT_MAX_RETRIES=50` 仍保留（用户配置的 UI 重试上限）；HTTP 402 余额不足仍立即停；
- `_step_succeeded` 仅作为执行器内部“命令完成回执/metrics”，不会覆盖 LLM 的 feedback/verify 判定；
  contact 步骤（pick/place/push）的机器人回报仍为“完成情况以图像为准”。

### 1.5 运动 proposal / 相对移动
- `propose_motion_real` 不再把 translation clamp 到 `MAX_MOTION_PROPOSAL_STEP_M`（传 `max_step_m=0`）；
  prompt 改为“controller applies as-is; YOU keep ≤0.02 m / safe”；
- `_phase_plan` 的相对 move 不再 clip 到 workspace（`clip_workspace=False`）；绝对 move 原样；
- `REAL_MOTION_SUFFIX` 移除 “controller clamps / deterministic safety layer gates gripper”，改为
  “you own the limit; no hard clamp / no release interlock”。

### 1.6 prompt 中新增的“自检责任”
- 规划：`PROMPT-ONLY MODE — THE CONTROLLER DOES NOT HARD-VALIDATE YOUR PLAN`
- 反馈：`PROMPT-ONLY MODE — NO HARD STEP VALIDATION / NO REPLAN CAP`
- 最终校验：`PROMPT-ONLY MODE — YOU ARE THE ONLY FINAL CHECK`
- 对齐：`PROMPT-ONLY SELF-CHECK` 替换原 deterministic layer/budget 段落
- 系统 prompt 的 “single-camera move is rejected / two-view consistency is rejected” 改为
  “you must / never” 的 LLM 自检措辞。

## 2. 仍然保留的（不是语义校验，无法变成 prompt）

- JSON 解析、字段/数值类型转换、camera pixel → 3-D 的标定几何换算（没有它无法得到动作坐标）；
- 底层执行器机械约束：IK 求解、关节限位 clip（`_check_joint_command`，超限时截断到硬件限位并
  warn）、速度/加速度限幅、控制周期、超时/看门狗（防止卡死）；
- 任务级 `LLM_ROBOT_MAX_RETRIES` 重试次数（用户设置）与 HTTP 402 停止；
- `LLM_ROBOT_ROUND_WALL_BUDGET_S` 墙钟看门狗（防单轮无限循环；可设 0 关闭）；
- 夹爪目标值本身是 0..1 的执行器范围（`np.clip` 到执行器范围，物理语义，不是策略判定）。

> 这些是“动作能不能被机械执行”的物理边界，不是“LLM 决策对不对”的校验。若连关节/速度/IK 硬件
> 边界也要去掉，机器人命令将不可执行/危险；当前实现保留它们在 executor 底层。

## 3. 真实探针 prompt_only_probe1（默认 `.env`：PROMPT_ONLY=1）

1 轮 stack/franka+robotiq：
- **success=True, verified=True**，2 steps、0 replans、align_corr 2、xy 18.25mm、z -0.66mm；
- 对齐门第 1/2 次 LLM 请求 `Δ=[0,-0.02,0]` → 直接执行（无 geometry/interlock 覆盖）；
  第 3 次 LLM 自行判定“连续 -y 无改善，stop nudging”并 abort；
- 事件中没有 `Watcher=`、没有 interlock/geometry veto、没有确定性 evidence/override；
- 所有 `[learn]` 都在 `[done]` 之后；
- 最终 LLM verify 判 aligned=true，控制器直接接受（prompt-only 无硬否决）；
  `steps_succeeded=1/2` 等确定性指标不再参与最终裁决。
- 产物：`artifacts/learning_transfer/prompt_only_probe1/`、`artifacts/logs/prompt_only_probe1.log`。

## 4. 测试

- 新增 `tests/conftest.py`：旧回归测试默认 `LLM_ROBOT_PROMPT_ONLY=0`（legacy strict）；
- 新增 prompt-only 断言：
  - `test_plan_real_repairs_rejected_single_view_plan` 追加：越界 pick 计划/反馈 **各 1 次调用直接接受**
    且 target 原样保留（0.6945 不被 clip/拒绝）；prompt 含 `PROMPT-ONLY MODE` 自检；
  - `test_safety_and_skill_memory.py::TestAlignmentGateBehavior` 追加：
    - prompt-only 下 `holding=false`/低 confidence/`aligned=true+release` → 直接 release，无 interlock；
    - prompt-only 下大 correction (0.12,-0.08,0.01) 不被 clip/dz 清零、`max_align_corrections=0`
      也不拦截预算，直接执行；
  - 原有 414 项 legacy 测试保持通过 + 3 项 prompt-only 专项测试（验证旧严格层未被破坏，作为可回退路径）。
- 全量：见 `tests/README.md` / `artifacts/logs/pytest-round4-stall-final.log`。

## 5. 风险与边界

- **按用户要求，默认链路没有硬安全兜底**：越界目标/过激 correction/误 release 会按 LLM 输出执行
  （仅机械关节限位与执行器范围保留）。prompt 已明确要求 LLM 自检；实际物理风险由使用者承担。
- 若后续需要安全模式，可设 `LLM_ROBOT_PROMPT_ONLY=0` 回退到旧严格校验（workspace/释放互锁/
  alignment 预算/Watcher/硬 replan 上限）。
- legacy 严格路径仅为了旧测试兼容而保留；默认 UI/agent 链路已不启用。
