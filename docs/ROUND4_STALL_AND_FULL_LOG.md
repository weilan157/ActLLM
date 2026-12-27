# 第 4 轮“越跑越差/时间不对/中间卡住”诊断 + 完整日志保留（2026-12-27）

用户第 4 轮日志（PROMPT-ONLY 默认链路）现象：
- 对齐门反复出现 `4-correction budget is spent` / `x corrections have oscillated (-0.02, -0.02, +0.04, +0.015)`，
  但新一次 place 的 `对齐确认 #1` 还没做任何 correction 就立刻 `LLM 判定中止`；
- 随后 final verify 不停 `replan` 同一个 place，轮次越拖越长，“越来越差、中间卡了”；
- 日志只有 `t=0.00s … t=21.60s`（仿真时间，环境重置会归零），没有墙钟；长对齐 LLM 调用期间看不到任何新行；
- 重置环境 / 切换环境后日志被清空，回看只剩当前轮。

## 1. 根因：新 place 继承了旧 place 的“对齐预算已用尽”历史

`orchestrator._align_check_real`（修前）：
```python
previous_attempts=[dict(item) for item in self.runner.alignment_history[-8:]]
```
它把**所有 place 步**最近 8 条对齐记录都塞给对齐 LLM。PROMPT-ONLY 下对齐预算不是硬限制，
是 LLM 从 prompt 里自检的“约 4 次 correction / 2 次 raise / 0.20 m / 90 s”。于是：
- 旧 place 因震荡 self-abort，记录里写着 “4-correction budget is spent / x corrections oscillated”；
- 反馈/最终校验再发一个新 place（新 step_index，执行器内部计数器其实已重置）；
- 新 place 第 1 次对齐调用仍看到旧 8 条记录（其中全是“预算用尽”），LLM 以为自己的预算也花完了 →
  `对齐确认 #1: LLM 判定中止`；
- final verify 见“未完成”又给 place 修正 → 再立即 abort → 循环。这正是日志里每轮 `#1` 直接 abort 的原因。

另有放大因素：`real_align_messages` 里的 history 是整个 conversation，旧 abort 原因（“budget spent”）
也反复出现在文本历史中；prompt 没有说明“预算是 per-place-step、新 place 从 0 开始”。

### 修复
1. 新增 `DemoController._align_previous_attempts()`：只返回 `step_index == runner._step_index`
   当前 place 步的记录（最多 8 条）；`_align_check_real` 只把它传给 LLM；
2. 对齐 prompt（`REAL_ALIGN_SUFFIX` / `build_real_align_messages`）明确：
   - 预算 **PER PLACE STEP**；新 place 从 0 开始；
   - `previous_attempts` 仅当前 place；对话里旧 place 的 “budget spent” 是过期根因上下文，
     **不得**据此在新 place 第一次对齐就 abort；
3. 反馈/最终校验 prompt 增补：
   - 旧 place 的 budget 属于旧步；新 corrective place 有全新预算，不要第一次对齐就因旧文本放弃；
   - 但若**连续两个全新 place** 都在对齐门因震荡/无收敛/预算 abort，不要继续发相同 place：
     换视角 re-ground、重新 pick/raise，或 `steps=[]` 停止重试；
4. 对齐 LLM 调用加墙钟耗时日志，`llm_latency_s` 写入该次 decision record；
5. 回归测试 `TestAlignmentGateBehavior::test_align_previous_attempts_are_scoped_to_current_place_step`：
   step_index=3 的旧 “old place budget spent” 不会出现在 step_index=7 的 `previous_attempts` 中。

### 1b. 探针 3 继续暴露：取消 geometry 信息后，LLM 靠腕部图猜方向会连续同向错修

修复历史作用域后跑 `prompt_only_probe3`：新 place 确实拿到全新预算，但 **同一方向连续修 3 次仍说没变化**
（-y ×3 / +y ×3），然后 self-abort、再 replan place；一轮 14 steps / 8 replans / 14 次对齐调用，
墙钟 **390.7s**（仿真仅 35.1s），最终因 thinking final verify 空内容（`finish_reason='length'`）失败。
原因：
- PROMPT-ONLY 之前把 geometry 投影整个删掉，LLM 只能看腕部图判偏移方向；腕部相机随夹爪移动，
  同一方向修正后画面“看起来”仍偏，LLM 继续同向修（实际已越过目标）→ 震荡/不收敛；
- 没有硬预算/重跑上限后，feedback 可以无限重发 place；
- thinking final verify 空 content 时直接 failure（没有非思考兜底）。

修复（仍然 **只做提示词**，不加 veto）：
1. **恢复 geometry 测量，但只作 prompt 信息**：prompt-only 下 executor 仍计算
   `object_pixel(s)` 的 XY residual，写进 `alignment_history` 的 `geometry` 与日志
   `几何测量（仅信息，不 veto/不替代 LLM 修正）`；**不**调用 interlock/evaluate_alignment，不 veto、不替换 corrections。
2. 对齐 prompt 要求 **每次回复都报 `object_pixel`/`object_camera`（可见时再报第二视角）**，
   下一轮 `previous_attempts` 会带 `geometry_xy_error_mm` / `geometry_correction_xy`；
   明确“腕部相机随夹爪移动，方向可能反；有测量几何时以测量 residual 的符号/大小为准”；
   测量误差没缩小或方向相反时不得继续同向修，应 raise/abort；
3. feedback/final-verify prompt 增补：连续两个新 place 都在对齐门因震荡/无收敛/预算中止时，
   不要继续发相同 place，必须换视角 re-ground / 重新 pick / 停止；
4. **操作型墙钟看门狗**（不是成功判定/语义校验）：`LLM_ROBOT_ROUND_WALL_BUDGET_S` 默认 **300s**
   （本地 `.env`=300；0 关闭）。controller.tick 若本轮墙钟超预算 → `warn` 记录
   “防卡死看门狗，不是成功判定” → 停止本轮进入 reflection / task-level retry；避免像 probe3
   那样 390s 仍在同一轮无限 place。

## 2. “时间不对、中间卡了”：只有仿真 t，没有墙钟；长调用不可见

- 日志的 `t=0.00s …` 是**仿真时间**：每轮重试环境重置后归零；不是墙钟。
- 对齐门/最终校验 LLM 调用是**同步**跑在 worker tick 里：调用期间仿真 `t` 几乎不动，
  controller 的事件列表要等 `controller.tick()` 返回后才由 session 追加，所以 UI 上既没有新行、
  `t` 也停着——看起来“卡了”，其实是在等 LLM（thinking 对齐门默认 60s 超时 + 重试）。
- 现在：
  - 每条日志行带 **`[MM-DD HH:MM:SS.mmm +会话秒]`** 墙钟前缀；
  - 事件记录携带 `wall` 生成时间（`executor._log` 写入）；session 事件行同时显示墙钟与 `t=仿真秒`；
  - 对齐门在调用前后各记一条：`请求对齐 LLM（第 N 次）… 开始 wall-clock 计时` /
    `对齐 LLM 返回（第 N 次，wall X.Xs；仅本 place 步历史参与预算）`；事件墙钟取自调用开始/结束时刻，
    即使整段在 tick 后一次性显示，也能看到真实等待秒数；
  - 初始 turn header 改为在**同步 planning 之前**写入日志，规划耗时可见；
  - UI 增加实时“墙钟 HH:MM:SS”标签（每 33ms 更新，worker 阻塞时也走）；环境画面标签显示
    `t=仿真秒 · 任务=本任务墙钟秒(含重试) / 会话=总会话墙钟秒`；
  - UI 日志面板的 tooltip 显示完整日志文件路径。

## 3. 完整日志保留（环境重置/切换不截断；落盘）

修前：
- `AgentSession._handle_reset()` 里 `self._log_lines = []` → 点“重置环境”日志清空；
- `_clear_display_state()` 也清空 `_log_lines` → 切换/重新加载环境日志清空；
- snapshot `log_text` 只取 `self._log_lines[-MAX_LOG_LINES:]`（1200 行）；

现在：
- `_handle_reset` **不再清空**日志，追加 `环境已重置（完整历史日志保留，不截断；后续轮次继续追加）`；
- `_clear_display_state`（load/切换）保留日志并追加环境标记；
- snapshot `log_text` 返回**全部** `_log_lines`（`MAX_LOG_LINES=0` 兼容保留，不再滚动截断）；
- 每个 session 同时写完整日志文件：
  - env `LLM_ROBOT_SESSION_LOG`：路径、目录或 `0/off` 禁用；
  - 未设置默认 `artifacts/logs/ui_session_<YYYYmmdd-HHMMSS>.log`；
  - 本地 `.env` 设置固定可查找路径 `LLM_ROBOT_SESSION_LOG=artifacts/logs/ui_session_full.log`
    （跨 session 追加，每行立即 flush；文件头含启动墙钟与 pid；每行含墙钟/会话秒；结束时写会话结束标记）；
  - 打开时在日志开头写 `───── 完整日志文件：<path> ─────`；UI tooltip 也显示 `log_path`；
- 测试：`test_session.py` 将 reset 断言改为保留历史 + 重置标记 + 落盘文件含 `fake done`/`环境已重置`/
  `会话结束`；`tests/conftest.py` 默认 `LLM_ROBOT_SESSION_LOG=0`，仅该测试显式写 tmp 文件。

## 4. 仍保留的日志范围/限制

- 文件是**纯文本追加**（无自动轮转/清理）；本地固定文件名会持续增长，需要时手动归档；
- 不记录原始图像；只记录日志行、事件墙钟/仿真秒、LLM 调用墙钟；API key 不写入；
- 日志文件路径默认相对当前工作目录（从仓库根启动 UI 时即 `artifacts/logs/…`）。

## 5. 真实探针与全量测试

- `prompt_only_probe3`（仅修 history 作用域后）：14 steps / 8 replans / 14 次对齐调用，
  墙钟 **390.7s**（仿真 35.1s），失败；暴露“取消 geometry 信息后 LLM 同向错修”、
  “连续新 place 仍被重发”和“thinking verify 空 content”三个问题 → 加了 geometry-only-info、
  per-place prompt 约束、watchdog（见 §1b）。
- `prompt_only_probe4`（geometry info + watchdog 后）：4 steps / 1 replan / 2 次对齐调用，
  墙钟 **113.4s**（仿真 10.9s）；对齐门历史作用域正确：新 place #1 没有拿旧预算；
  geometry 读数 17.2mm → 11.6mm，LLM 判 aligned 并释放。**但是** `stack_success=False`
  （xy 58.54mm、z -50mm，红块落在蓝块旁边桌面），`verified_success=True`——最终校验 thinking
  误判 aligned；这是取消硬否决后的直接风险。已再强化 verify prompt 的“支撑高度”检查
  （同一高度两方块都在桌面、蓝块顶面完整可见 → 必须 aligned=false），并强化对齐 prompt
  “geometry residual 是相对计划 target_xyz，不是独立相对蓝块；target 像素错时小 residual 不代表对齐”。
  该误判说明：PROMPT-ONLY 无硬兜底时，最终成功完全依赖 LLM 视觉判断，不能保证不误判。
- 探针 `prompt_only_probe2` 是修复过程中临时漏 `import time` 的无效结果（alignment callback NameError），
  已修；不作为结论。
- 全量：**417 项；414 passed / 3 个已知 OpenGL 渲染/清理 flake**
  （`test_real_mode_controller_with_scripted_vision_client / test_failed_step_reports_detailed_process_and_skill_refinement / test_llm_raise_then_release_decision_is_executed`，
  单独重跑 3 passed 85.45s）；覆盖率 **79.62%**（13882 statements）；耗时 559.47s；
  日志 `artifacts/logs/pytest-round4-stall-final.log`。
- 全量：见 `tests/README.md` / `artifacts/logs/pytest-round4-stall-final.log`。
