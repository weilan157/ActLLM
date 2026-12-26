# 为什么“多次重试没学到空间位置” + 空间记忆/重复失败/对齐振荡修复（2026-12-26）

## 1. 用户 UI 日志的诊断（第 2 轮起，33 次重试，最终 402）

日志里不是“完全没学到”——LLM 每轮都在产出 `lesson`、`refined_skill`、`common_skills`、
`abstract_principles`，也知道“单视角 pick 会放大约 5–7cm 误差”“别连续 ±y nudge”。真正的问题是：

1. **只有文字规则，没有可复用的空间锚点**：`keep_memory=True` 保留了技能/playbook/对话，但
   没有把“这个 scene/seed 里哪个 `target_xyz`、哪个 camera+pixel 真的抓到了红块、哪个放置点真的
   通过了蓝块顶面对齐”存下来。每轮 reset 回同一 seed 后，模型仍要从 10px 小图重新猜坐标，
   相同的错误会重演。
2. **重复完全相同的失败动作**：第 13–32 轮反复使用
   `pick target_xyz=[0.5637,-0.0190,0.1209]`（单视角），下降停在 z≈0.118（桌面以上 ~10cm），
   夹空后继续重试。文字 lesson 说“不要重复”，但计划仍复用了同一组数字/像素。
3. **没有“成功就记空间、失败就避让”的闭环**：没有把成功的抓取点/放置点写回下一轮，也没有把
   本轮实际失败的目标点/像素对列入下一轮禁止清单。空间学习只停留在 prose。
4. **对齐方向用 wrist “peek” 视觉猜，导致 ±y 振荡**：日志出现
   “几何差与上一次修正方向相反（object_pixel 不稳定），不采用”后，LLM 仍轮流请求
   `+y/-y 12–22mm`，4 次修正预算耗尽；而几何仲裁其实给出更可信的 residual（如 20–49mm）。
   UI 这轮仍是默认“最多 4 次修正”，没有启用 benchmark 的 1/1 断路器。
5. **预算与 API 问题**：`LLM_ROBOT_MAX_RETRIES=50` 被 33 轮重复失败消耗；最后
   `DeepSeek HTTP 402 Insufficient Balance` 才中断。402 不可通过重试恢复，应在第一次出现时停止。

## 2. 本轮实现的修复

### 2.1 场景专属空间记忆 `spatial_memory`（LLM 自己写，不是控制器/仿真器注入）

- 反思 JSON 新增 `spatial_memory` 列表，每条：
  `kind (grasp|place|target|object|view)`、`object`、`target_xyz`、`camera`/`pixel`（可选
  `camera2`/`pixel2`）、`confidence`、`evidence`。
- prompt 明确：**这是唯一允许写坐标/像素的学习层**——只对当前 reset scene/seed 有效、绝不跨
  robot/scene 迁移；只记录“有证据”的点：确认抓取并抬起的 pick target、对齐通过并释放的 place
  target / 顶面中心、两视角确认稳定的物体点；失败/空气抓/滑脱的低置信或省略；下一轮失败就修订。
- controller 保存/合并（同 `(kind, object)` 更新，最多 10 条），在 plan prompt 中显示
  `SPATIAL MEMORY for THIS reset scene/seed`，在 reflection prompt 中显示现有条目让 LLM 修订；
  `[learn] 空间记忆(...)` 日志可见。
- **生命周期**：`reset(keep_memory=True)` 且 seed 不变 → 保留；seed 改变/普通 reset → 清空
  （不同场景的坐标无效）；`export_memory()` **不导出**它，`import_memory()` 不导入——跨构型迁移
  仍然只有抽象/公共技能，空间坐标不迁移。
- 该记忆由 executed trace 里的真实 step params 与结果支持，不读 `sim.targets`/oracle 位置。

### 2.2 失败动作避让 + 规划重试

- `_failed_action_entries()` 从本轮 `feedback_history` 的 supervisor 失败判断与失败的
  `step_outcomes` 中提取实际失败的动作（`pick/place/push/move` 的 `target_xyz`、
  relative deltas、camera+pixel 对）。**只记失败的那一步**——同一失败轮里成功的 pick 不避让。
- `avoid_actions` 仅保留上一失败轮；成功轮清空；`keep_memory` 同 seed 保留。
- plan prompt 显示 `FAILED ACTIONS TO AVOID — exact actions failed in previous round`。
- `plan_real` 在规划校验阶段检查：若计划重复上轮失败动作（target 4mm/relative 4mm/pixel 2.5px
  内），视为校验失败，带着具体冲突进入**已有的 3 次修复循环**，要求换视角/像素/深度/目标；
  prompt/repair 都明确“不要复用同一组数字/像素”。
- 这直接针对日志中连续 20 轮复用 `[0.5637,-0.019,0.1209]` 的锚定。

### 2.3 对齐：采用实测几何 residual + 振荡断路器

- 之前：LLM 只要给了任何 dx/dy，就用 LLM 的视觉 delta；geometry fallback 只在 LLM 给 0 时用。
  日志证明 wrist “peek direction” 会翻号，LLM delta 与几何 residual 相反时把误差推大。
- 现在 `runtime/alignment.py`：当 LLM 选择 `action="correct"` 且控制器有实测 `geometry.correction_xy`
  时：
  - 若几何方向与上次修正不冲突 → **用几何 residual（按单次上限裁剪）覆盖视觉猜测**，
    日志 `采用实测几何差修正 Δ=...；LLM 视觉请求 Δ=...`；
  - 若几何方向与上次相反（`object_pixel` 不稳定）→ **不再接受 LLM 反向 nudge，直接 abort
    交给重规划**（`oscillation_rejected=True`），避免 ±y 无限 ping-pong。
  - LLM 仍决定 release/correct/raise/abort 与 holding；控制器只提供更可靠的几何测量与安全断路器。
- align prompt：previous attempts 现在带 `geometry_xy_error_mm`、`geometry_correction_xy`、
  `geometry_correction_used`；规则明确“信任实测 geometry，不要凭 wrist peek 猜符号；若同向
  veto 重复或方向翻转，就 raise/abort 重接地，不要链式 nudge”；不再声称“没有尝试上限”。

### 2.4 重试成本/API 安全

- `run_with_retries` 与 UI `AgentSession` 都增加：
  - **402/Insufficient Balance 立即停止**（`stopped_reason="api_unavailable_balance"`，日志
    “停止重试；请充值后重新开始任务”），不再继续消耗重试；
  - **相同失败计划停滞保护**：连续相同 plan signature（步骤 type+params）达到
    `LLM_ROBOT_MAX_STAGNANT_ATTEMPTS`（默认 **4**）就停止重试（`stopped_reason="stagnant_same_plan"`），
    避免 33 轮烧预算。可通过 env 调整/设 0 关闭。
- 注意：`.env` 里仍默认 50 次上限；停滞/402 是额外的提前停止护栏；本次没有改 50 默认值。

## 3. 真实 API 探针（spatial_probe9，2 轮 stack/franka+robotiq，seed 0）

`artifacts/learning_transfer/spatial_probe9/`（API 连通性 ping 成功之后）：

- **Round 1 成功**（4 steps，XY 7.02mm）并记录 3 条空间记忆：
  - `grasp red cube`：`target_xyz=[0.4068,0.1722,0.0169]`，wrist `[115,175]` + front `[148,158]`，
    confidence 0.9，evidence=“已确认中段夹持+抬起”；
  - `place blue cube`：`target_xyz=[0.6189,0.0995,0.0215]`，wrist `[120,165]` + front `[140,178]`，
    confidence 0.9，evidence=“对齐门通过（XY residual 2.6mm）并释放叠上”；
  - `object blue cube`：顶面中心同坐标，confidence 0.85。
- **Round 2** 读到这 3 条记忆，并因失败更新：
  - 把 place 记忆 confidence 降到 0.5，evidence 记录“round1 wrist 像素过了，但 round2 被 held cube
    遮挡 → 改用 overhead 接地”；
  - 新增 overhead `object blue cube [108,93]`，confidence 0.7；
  - `avoid_actions` 记录了本轮失败动作（旧实现把整轮所有动作都列入，探针后已改为**只列真正失败的
    step**，避免把同一轮成功的 pick 也禁止）。
- 探针证明：**空间锚点能由 LLM 在成功后写出、下一轮能读到、能按失败修订**；`export_memory()` 中
  不包含这些坐标（跨构型迁移仍不带坐标）。
- Round 2 仍失败（XY 7.36mm 但 z 偏高 +53mm），说明空间记忆还需要更多轮验证/更准确的 place
  顶面 z；但它已不再是“完全没学到位置”。

## 4. 现在仍要做/未验证

- 用户这轮 33 轮 UI 场景没有在修复后重跑（长时间真实重试成本高，且当时 API 余额耗尽）。
  新代码需**重启 UI** 才会加载；建议 `.env` 设 `LLM_ROBOT_MAX_ALIGN_CORRECTIONS=1`、
  `LLM_ROBOT_MAX_ALIGN_RAISES=1`、`LLM_ROBOT_MAX_STAGNANT_ATTEMPTS=4`（或直接用当前默认：
  几何 residual 覆盖 + 振荡断路器已能在 4 次预算内阻止翻号 nudge）。
- `spatial_memory` 是否显著提高长重试成功率，还需真实多轮 A/B；本轮只验证了记录→注入→修订链路。
- 建议下一步：把 `spatial_memory` 的 grasp/place z、hover 高度与相机对在 UI 里展示；对同一 seed
  的第 2 轮开始比较“用记忆” vs “不用记忆”的首次成功轮次和步数。若某条记忆连续失败，让 LLM 在
  反思里显式降置信度/换 overhead 顶面点。
- 其它：日志中单视角 z=0.121（桌面之上 10cm）仍可能来自模型手写 `target_xyz` 而非像素反投影；
  prompt 已要求 pick 用 camera+pixel 而不是手算 z；`avoid_actions` 会拦住重复同一组数字。

## 5. 验证

- 全量 **414 项收集；413 passed / 1 failed**：1 个失败为已知 Genesis/OpenGL 清理 flake
  （`test_llm_abort_decision_keeps_gripper_closed_and_replans`，单独重跑 25.40s 通过），
  覆盖率 **79.86%**（13644 statements）；日志 `artifacts/logs/pytest-spatial4-final.log`。
- `tests/test_retry_runner.py` 新增 `test_spatial_avoid_matcher_and_retry_loop_guards`（空间避让
  匹配、402 立即停止、相同计划停滞停止）；`test_runtime_modules.py` 增加“几何 residual 覆盖视觉
  delta / 振荡断路器不放过非零 LLM 修正”断言；`test_real_robot_input.py` 的 scripted 反思带
  `spatial_memory`，断言下一轮 plan prompt 含 `SPATIAL MEMORY` 与记录的 target_xyz、reset keep_memory
  保留空间记忆。`test_safety_and_skill_memory.py` 的
  `test_geometry_overrides_llm_guessed_metric_correction` 更新为新的“实测几何优先”契约。

## 6. 第 9/10 轮日志复盘：为什么还是没有“越来越好”（2026-12-26 晚）

用户新日志（空间记忆已生效）：

- 第 9 轮：pick 成功；place 顶面锚点 `z≈0.0488`；对齐门第一次实测几何差只有 **5mm**，
  施加 5mm 修正后几何误差却变成 **32.9mm 且方向反号** → 振荡断路器中止重规划。
  LLM 随后用 wrist `[120,185]` 重新接地（z 降到 `0.0267`，再次降到 `0.0051`），实际点到了
  **蓝块底部/桌面**而不是顶面；把夹持方块压到旁边，滑脱失败。此时空间记忆里明明还有
  `place blue cube top face [0.6,0.095,0.049] conf=0.94`，同时也有
  `object blue cube [0.604,0.099,0.009] conf=0.85`（z≈base）——两个冲突锚点没有 surface
  语义，LLM 选错了。
- 第 10 轮：复用正确的 grasp 锚点；place 目标 `z≈0.0487`；几何先报 36mm、修正后剩 7mm，
  对齐通过；但下降时 `held_object_slipped`（closedness 0.54→0，held object 消失/滑脱），
  方块**碰巧掉在蓝块上**，最终校验判 aligned，被记为成功，并立刻 `speed_optimize`。
  这一轮用了 4 steps / 1 replan / 2 corrections / 12.75s，而之前 3–8 轮多次是
  2 steps / 0 replan / 1 correction / ~10.5s。

### 6.1 根因（为什么不是单调变好）

1. **几何 residual 本身会抖动/跳变**：5mm→修正 5mm→32.9mm 反号，说明 `object_pixel`/目标测量
   不稳定。断路器阻止了继续 ±y ping-pong，这是对的；但它只给“重规划”，没有阻止 LLM 接着用
   **低层 base-level 像素**覆盖已验证的顶面锚点。
2. **空间记忆缺少“表面角色”**：`place` 顶面锚点（z≈0.049）、`object` 中心/base 点（z≈0.009）、
   `final_stack` 顶（z≈0.127）都存成 `target_xyz`；没有 `surface` 字段和“place 必须用 top face”
   的硬一致性检查，模型重新看 wrist 图时容易被蓝块底部/侧面像素带偏。
3. **“滑脱后碰巧成功”被当干净成功**：最终状态达标 ≠ 过程可靠。第 10 轮是 `held_object_slipped`
   后恰好落上去，监控已报 slip，但成功标签没有区分 clean vs lucky；LLM 随后选择
   `speed_optimize`，可能去优化一个靠偶然滑脱的脆弱流程。
4. **单轮波动被当成趋势**：3–8 轮多次成功，第 9 轮失败，第 10 轮恢复但更慢；这是闭环控制里的
   感知/接触方差，不是“学习完全没效果”。但没有“干净成功率 / 首次成功 / 滚动均值”的统计，
   用单轮看好坏会得到“时好时坏、没有越来越好”的体感。
5. **空间记忆条目冲突且未清理**：第 9 轮结束仍有 6 条（正确 top 锚点 0.94、base 对象 0.85、
   slip 后红块 0.6、final stack 0.9 等）；缺少“哪条是放置锚点、哪条是历史/当前对象”的权威排序。
6. **速度目标在失败后回退**：第 9 轮失败触发 raise/re-ground，第 10 轮多花 steps/replans；
   这属于失败恢复成本，不能被理解为“学习越学越慢”。

### 6.2 本轮追加的修复

- **`spatial_memory.surface`**：`top | center | base | side | final_stack`。prompt 强制
  `place` 必须是 `surface="top"`；`object` 一般记录 center（z≈中高），base/side 不能拿去做 place；
  冲突/过期条目降置信度或删掉。
- **空间锚点一致性校验（`_spatial_anchor_conflict`，规划校验阶段）**：
  - 若 **place target z 比高置信（≥0.8）的已验证顶面锚点低 >1.8cm** → 判为 base/side 点击，
    进入 3 次规划修复循环，要求重新点顶面/保留已验证锚点；
  - 若 **pick target z 比高置信（≥0.85）的 grasp 锚点高 >4cm** → 判为空气/桌面点击，同样修复。
  - 这是用 **LLM 自己写下的已验证锚点** 做一致性检查，不读取仿真 target；对旧日志里的
    `[120,185]`、`z=0.0267/0.0051` 这类重新接地会在执行前被拦下要求改点。
- **干净成功 vs 幸运成功**：reflection summary 增加 `RELIABILITY WARNING`（若本轮出现
  `held_object_slipped` / `gripper_empty_while_holding` / `object_disappeared` 而最终却
  aligned），明确要求把它当 LUCKY/PARTIAL，不要 `speed_optimize`；`round_history` 与
  outcome ledger 新增 `clean_success`、`monitor_alerts` 供跨轮趋势判断。
- **对齐提示词**：明确“5mm 修正后 residual 跳到 >25mm 属于测量不一致”，不要再追着反号 residual
  点 base/side；先 raise + 保留/重读 verified top-face 锚点；同时重述 geometry 优先与振荡中止。
- **跨轮趋势**：outcome ledger 现在带 clean_success 与 monitor_alerts；prompt 要求用多轮趋势
  判断，不能因单轮失败就丢掉已验证顶面锚点，也不能因滑脱成功就宣告干净配方。

### 6.3 现在应如何判断“越来越好”

- 不要用单轮“成功/失败”看：第 9 轮失败→第 10 轮成功是重试机制在工作；需要看
  **干净成功率（clean_success）/ 首次成功轮 / 滚动 steps、replans、corrections、sim time**。
- 第 10 轮应记为 **lucky/partial**（有 slip），不是 clean；下一轮应优先把下降/释放做得更稳，
  再谈 `speed_optimize`。
- 修复后建议重启 UI 重跑同一 seed 多轮；预期第 9 轮类场景不会再拿 base-level z 去覆盖
  top-face 锚点（会在 plan 修复阶段被要求重新接地），第 10 轮类滑脱会被标成非干净成功。
- 仍未验证：这轮修复没有重新跑用户的 33 轮 UI seed（目标/种子未知且需真实重试预算）；
  下一轮真实运行后才能给出 clean_success 的 A/B 数字。

## 7. 第二次 UI 日志复盘：为什么“改了后更差”及回退（2026-12-26 晚）

用户第 1–4 轮日志显示：pick 基本成功，但 place 在第 1/2 轮被“对齐修正已达上限 1 次”中止，
第 3/4 轮对齐通过后在下降中滑脱（`held_object_slipped`），4 轮全失败——比之前更差。
其中前两条是我们上一轮引入的**真实回归**：

### 7.1 根因与本轮回退

1. **`.env` 的 1/1 对齐预算太紧（我们上一轮加的）**
   - 过去代码默认是 `MAX_ALIGN_CORRECTIONS=4`、`MAX_ALIGN_RAISES=2`；上一轮为了防 33 轮
     ping-pong，我们把本地 `.env` 改成了 1/1。
   - 新日志第 1、2 轮显示：9mm/19.8mm 修正后，几何还给出 **同方向 12mm** 的残差，本可再用
     一次小修正收敛，却被“已达上限 1 次”中止。**1/1 是过紧的回归，已恢复 4/2**。
   - 防循环应靠“振荡断路器 + 失败动作避让 + 停滞上限 + 402 停止”，而不是卡死合法的小修正。
2. **振荡断路器把“小幅过冲”也当 ping-pong（我们上一轮加的）**
   - 第 2 轮有 3.7mm、12mm 的反向残差（仍在 15mm 释放容差附近），旧逻辑一律 abort；
     实际上可能只是上次修正的过冲。
   - 现在：只有 **反向 residual ≥15mm** 才触发振荡断路器；<15mm 视为过冲，允许继续收敛/释放。
     `geometry_fallback_correction` 阈值改为 15mm；相关测试明确“7.8mm 过冲允许、36.8mm 反向中止”。
3. **空间记忆把正确的 `target z≈0.051` 覆盖成 hover `z=0.133`（我们上一轮没防住）**
   - 第 3 轮结束后 memory 出现 `[target:blue cube] z=0.133 conf=0.5`，第 4 轮直接拿它当 place target；
     之前第 2 轮的 `z≈0.051` 被同 `(kind,object)` 合并覆盖掉。
   - 现在：
     - 合并键包含 `surface` 与 z，**冲突 z 不再覆盖**（`.051` 与 `.133` 并存，最多 12 条）；
     - 规划校验新增 **place z 高于最低 top/target 锚点 >6cm → 判为 hover 高度**，进入修复；
       round 4 的 `z=0.133` 会被 `0.051` 锚点拦下并要求重接地；
     - prompt 明确：place 只能用 `kind=place` + `surface=top`，不能用 `kind=target`/`object`，
       z≈0.133 是 hover 不是顶面；不得用 hover 点覆盖已验证 top 锚点，冲突点击记为低置信 `view`。
4. **第 3/4 轮“对齐通过后下降滑脱”不是预算回归**
   - 两轮都对齐通过（`closedness≈0.57`），然后在 slow descent 中 closedness 跳到 1.0、
     `held_object_slipped`；这属于夹持裕度/下降扰动问题，之前日志也出现过（常被滑脱后
     碰巧落上层误判成成功）。本轮恢复 clean_success 标记，但这部分**目前仍未根治**：
     `.env` 预算与空间锚点修复主要解决第 1/2 轮；下降滑脱仍需后续加“下降前/中夹持复核”或更稳的抓取。

### 7.2 重测预期（需重启 UI）

- 第 2 轮类“同方向 12mm 再修正”应能使用 4/2 预算继续，不再被 1 次卡死；
- 小反向 residual（<15mm）不再无谓 abort；大反向（≥15mm）仍中止重规划；
- 第 4 轮类 hover `z≈0.133` 会被保留的 top 锚点 `z≈0.051` 拒绝并要求重新点顶面；
- 第 3/4 轮类下降滑脱仍可能发生；若发生，最终 aligned 会标为 `clean_success=False`；
  建议下一步在 `settle` 前加夹持复核（closedness 近 1.0/接触力近 0 → 中止下降并重抓）。

### 7.3 验证

- 针对性：`test_retry_runner.py`、`test_runtime_modules.py`、`test_safety_and_skill_memory.py`、
  `test_transfer_learning_metrics.py` **59 passed**；新增 hover z 冲突、15mm 阈值、过冲/振荡
  区分断言。全量结果见 `artifacts/logs/pytest-spatial4-final.log`。

## 8. 第三次 UI 日志复盘：为什么“彻底改坏了”（2026-12-26 晚）

新日志：第 2/3 轮 place 仍失败，第 3 轮反思后下一次重试直接：

```
[error] 重试启动失败: RuntimeError: ... ValueError: plan repeats an action that
already failed in the previous round of this same scene: {... place ...}
```

之后**重试循环结束**，不再有第 4 轮。这是本轮最严重的回归，另有振荡重启问题：

### 8.1 根因

1. **失败动作避让从“提示 + 修复”变成了硬失败，直接杀死重试**
   - 第 3 轮 place 失败后，`_failed_action_entries` 把它写入 `avoid_actions`；
   - 下一次重试的 LLM 仍给出同一动作（同 `target_xyz/pixel`）；`plan_real` 校验报
     “plan repeats an action...”，3 次修复仍未改掉 → 第 3 次抛 `ValueError`；
   - UI `_begin_retry_attempt` 捕获 start 异常，只打印“重试启动失败”并返回 False →
     `_finish_run` 结束整个任务。**不是变慢，是重试启动不了。**
   - 修复：`avoid_actions` 与 `spatial_anchor_conflict` 都改为**软约束**——先让 LLM 用具体冲突
     修复（3 次）；若最后一次仍冲突且 JSON 已解析成功，**接受该计划继续执行**（不再抛异常），
     由停滞上限/clean success/下一步反思来限制。硬校验（工作空间、双视角不一致等）仍然抛错。
   - 新增测试：`test_plan_real_repairs_rejected_single_view_plan` 追加“连续 3 次都复用被禁动作 →
     仍返回 plan、不抛异常、calls==3”。
2. **15mm 小过冲豁免让小幅振荡重新变成“耗完预算”**
   - 第 2 轮：12.4 → 8.3 → 13.2 → 13.2 mm，方向来回翻，4 次修正被用完；
   - 第 3 轮：8.1 → 11.0 → 12.8 → 21.6 → 24.8 mm，残差越修越大仍继续；
   - 原来的方向断路器对 <15mm 全放行，等于把 33 轮 ±y 的老问题缩小成“厘米级 ping-pong”。
   - 修复：新增**收敛断路器**（`last_xy_error_m`）：
     - 修正后残差比上次**增大 >15%** → 立即 abort；
     - 修正后残差基本没下降（≥上次 -1.5mm，同向或反向）→ abort；
     - 只有“反向但确实变小”（如 12.4→8.3）才按过冲允许；
     - 大反向（≥15mm）仍由振荡断路器拦截。
   - 上述 12→8→13、8→11 这类序列现在会在第 2 次 gate 就中止去 re-ground，不再耗满 4 次预算。
3. **最终校验不可用 + 同一动作重试**：第 3 轮最终校验因 two-view reprojection 24.81px 失败，
   回退规则报错；这不是重试被杀的根因，但会作为一轮失败进入反思/重试；避让软约束后下一轮
   仍可启动。

### 8.2 现在仍没解决的

- **下降中滑脱**：第 2/3 轮再次出现“对齐通过后在 slow descent 里 closedness→1.0、
  `held_object_slipped`”，这是当前成功率的主要瓶颈；下一步必须在 settle 前/下降中加
  **夹持复核 + 立即中止**（closedness 近 1.0 或接触力近 0 → 不释放、保留夹爪、重新抓），
  或提高抓取裕度。本轮没有修这个物理问题，不能再把它归因于对齐预算。
- **空间记忆的 place 锚点 z 仍然可能记成 base**（第 3 轮日志 `place:blue cube z=0.01 conf=0.7`）；
  之前的 1.8cm 下降 guard 只拦 conf≥0.8 的 place 锚点，conf=0.7 的 base 锚点可能漏过。
  后续应让 `place` 锚点记录 **surface=top**，或从对齐/释放成功事件里自动补一条
  verified top-face anchor（不读仿真 target）。
- 不再通过“硬禁动作”保证不重复失败；避免重复现在依靠 prompt + 修复 + 停滞/clean 反思。
  如果 LLM 一直复用同一失败动作，会由 UI 的相同失败计划上限（默认 4 次）停止。

### 8.3 验证

- 针对性：`test_runtime_modules.py` 新增收敛断路器断言（残差停滞/增大 abort，真正改善才放行）；
  `test_retry_runner.py`/`test_safety_and_skill_memory.py`/`test_real_robot_input.py` 的修复测试
  通过；全量见 `artifacts/logs/pytest-spatial4-final.log`。
