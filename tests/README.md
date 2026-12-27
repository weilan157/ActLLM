# ActLLM 测试分层与运行指南

对齐 `X-Square-Robot/xr-harness` 的测试策略而来（对照记录见
[../docs/XR_HARNESS_TEST_ALIGNMENT.md](../docs/XR_HARNESS_TEST_ALIGNMENT.md)）。核心原则：

- 无密钥测试默认应全绿；带真实 DeepSeek 密钥的 e2e 自动跳过，不阻塞 keyless 运行。
- 只 mock 昂贵或非确定性的边界（LLM HTTP、时钟/故障注入）；下游执行器、仿真、数据读写保持真实。
- 验证外部世界（重新读文件/Parquet/日志、独立校验），不只看命令自己的“成功”文本。
- 通过**真实入口**（安装后的 `llm-robot` console script、真实 `DemoWindow`、真实 DexSuite worker）验证。
- 隔离资源：Qt/Genesis 的 e2e 在干净子进程中运行；临时目录用 pytest `tmp_path`；会话/场景 teardown 后关闭。

## 分层与命令

```powershell
cd C:\Users\20311\Desktop\actllm
$env:PYTHONUTF8 = '1'
```

| 层 | 命令 | 覆盖 / 说明 |
|---|---|---|
| 快速单元（~14 s，无 DexSuite 建场） | `pytest -q -m unit`（或按文件：`tests/test_agent_modules.py tests/test_architecture.py tests/test_lerobot_dataset.py tests/test_real_robot_input.py tests/test_robodojo_protocol.py tests/test_video_compression.py tests/test_snapshot*.py tests/test_recording.py tests/test_session.py`） | 规划/解析/规则、架构边界、LeRobot v3 读写/校验、真机多模态输入/像素反投影、RoboDojo 协议/审计、视觉 token 压缩 A/B、录制 seam、成员状态机 |
| RoboDojo 严格对齐审计 | `llm-robot robodojo protocol` / `llm-robot robodojo audit --out artifacts\\robodojo\\alignment_audit.json` | 42 任务目录、252/6300 排程、SR/Score 宏聚合；输出“0/42 可运行、无分数可报”的 15 项差距清单（见 [docs/ROBODOJO_ALIGNMENT.md](../docs/ROBODOJO_ALIGNMENT.md)） |
| 期望输出快照 | `pytest -q tests/test_snapshots.py tests/test_agent_modules.py` | 确定性规则规划 golden JSON + prompt SHA-256 |
| 性能预算门禁 | `pytest -q tests/test_performance.py`（或 `python benchmarks/perf_gate.py`） | UI 构造、轻量导入、CLI help、专家缓存、推理、数据集导出预算；打印 JSON |
| 真实 API（带密钥，缺密钥自动 skip） | `pytest -q tests/test_live_deepseek.py` | `DeepSeekClient.connectivity_check`；真实 DeepSeek `plan → feedback → verify` 三层调用 |
| 真实入口 e2e（无密钥） | `pytest -q tests/test_cli_e2e.py` | 已安装 `llm-robot.exe`：`--help`、`dataset export/inspect/validate`、损坏数据非零退出、离线 `run` 后独立读报告 |
| 真实仿真/UI e2e（较慢，~70 s） | `pytest -q tests/test_session_integration.py tests/test_ui_e2e.py tests/test_record_demo_e2e.py` | 干净子进程：worker 线程真实 DexSuite、真实 Qt 窗口按钮→执行→完成、真实 `record-demo` 写出并重读 LeRobot 数据集 |
| 全量回归 | `pytest -q` | 417 个用例；最近覆盖率全量 **414 passed / 3 failed**（3 个 OpenGL 清理 flake，单独重跑通过），无 key 时真实 API 的 3 项自动 skip（2 项 real 模式 integration 仍运行） |
| 覆盖率门禁（全量，约 6 分钟） | `pytest -q --cov=llm_robot --cov-report=term-missing --cov-report=html:artifacts/coverage/html --cov-fail-under=70` | 当前基线 **79.62%**（13882 statements，2829 missing；CLI/UI 大部分路径在子进程，未计入覆盖率统计，所以是保守下界）；`[tool.coverage.report] fail_under=70` 作为回退门槛 |
| 全环境真机 benchmark | `python benchmarks/real_robot_envs.py --tag final --camera-size 240` | 11 个 DexSuite 单臂环境、真实多模态 DeepSeek；结果含 plan/events/最终目标位置/`sim_task_success`，写 `artifacts/all_envs/<tag>/results.json` |
| 视觉上下文压缩 A/B | `python benchmarks/visual_context_ab.py` | 真实 DeepSeek VLM QA（original vs Astra 重建）+ reach/pick_place 机器人 A/B；写 `artifacts/visual_context_ab/{qa_results,robot_results}.json`、`qa_difference.png` |
| 任务级重试 + 反思技能 | `python benchmarks/retry_matrix_bench.py --envs all --manipulators all --retries 50`（默认 50 次重试；`--compat-only` 只扫描组合兼容性） | 环境×机械臂矩阵；失败→反思→保留 skill memory 的 reset→同一任务重试；写 `artifacts/retry_matrix/.../results.json` |
| 机械臂/夹爪迁移 + 多轮统计 | `python benchmarks/transfer_learning_bench.py --source-rounds 3 --rounds 2 --targets ur10:robotiq franka:ability` | 源多轮学习→语义记忆→目标 scratch vs transfer A/B；速度/精度/轨迹逐轮指标；写 `artifacts/learning_transfer/<tag>/{results.json,SUMMARY.md}` |

## 标记

`pyproject.toml` 注册了：`unit`、`integration`、`e2e`、`live_api`、`performance`、
`snapshot`。可单独用 `pytest -m live_api` / `pytest -m "integration and not live_api"` 选择。
未打标的历史测试（`test_core.py`、`test_deepseek_e2e.py`）保持原样作为完整回归基线。

当前收集 417 项：`unit` **309**、`integration` **6**、`e2e` **4**（`record-demo`
同时属于 integration/e2e）、`live_api` **3**、`performance` **1**、`snapshot` **2**，
另有未打标 93 项（含原始 84 项回归）。

**最近一次全量覆盖率运行**（`artifacts/logs/pytest-round4-stall-final.log`）：
**414 passed, 3 failed, 40 warnings in 559.47s**，总覆盖 **79.62%**（`agent/retry_runner.py`
87%、`agent/orchestrator.py` 86%、`core/real_robot.py` 90%、`vision/video_compression.py` 91%、
`vision/visual_context.py` 97%）。**本轮 3 failed 为已知 Genesis/OpenGL 清理 flake（`test_real_mode_controller_with_scripted_vision_client / test_failed_step_reports_detailed_process_and_skill_refinement / test_llm_raise_then_release_decision_is_executed`）；单独重跑 3 passed（85.45s）**。
`tests/test_retry_runner.py` 7 项全通过（含 LLM playbook / outcome ledger / 语义记忆导出导入 / 空间避让与 402/停滞护栏）；`tests/test_session_retry.py`
2 项全通过（UI 自动重试与“重置环境保留技能”）；`tests/test_transfer_learning_metrics.py` 3 项全通过（几何堆叠
成功/XY-Z 误差、TCP 路径/多余横移/方向反转/jerk、arm:gripper 解析）。桌面上同时运行另一个 UI 时，共享 `C:/quadrants_cache/qdcache`
会触发 PermissionError；本轮用 `QD_OFFLINE_CACHE_FILE_PATH=artifacts/qdcache_test` 隔离缓存。

## 文件说明

| 文件 | 层级 |
|---|---|
| `test_core.py`、`test_deepseek_e2e.py` | 原始 84 项回归（含真实 DexSuite 物体交互、mock HTTP e2e） |
| `test_agent_modules.py` | 规划层契约/兼容/依赖方向/prompt SHA |
| `test_lerobot_dataset.py` | LeRobot v3.0 Parquet writer/reader/stats/validate/export |
| `test_architecture.py` | 分层依赖、轻量 import、旧→新 facade 同一性 |
| `test_recording.py` | `ActionChunkRunner.on_transition` → canonical 帧 → LeRobot episode |
| `test_session.py` | 后台 `AgentSession` 命令/快照/暂停/重置/LRU 缓存（fake controller）；**完整日志跨 reset 保留不截断 + 墙钟前缀 + 落盘 `LLM_ROBOT_SESSION_LOG` 文件** |
| `test_ui_window.py` + `_ui_window_suite.py` | Qt 窗口快照消费（fake session）；外层 wrapper 在干净进程运行；**思考模式四复选框（规划/反思、过程监督、对齐门、最终校验）→ env 联动（过程监督不再联动对齐门）** |
| `test_session_integration.py` | 真实 DexSuite 在 worker 线程加载/执行/关闭（干净子进程） |
| `test_ui_e2e.py` | 真实 `DemoWindow` + `AgentSession` + DexSuite 点击运行（干净子进程） |
| `test_cli_e2e.py` | 真实 `llm-robot.exe` CLI 与外部产物校验 |
| `test_record_demo_e2e.py` | 真实 `record-demo` CLI → v3 Parquet → 独立读取/校验 |
| `test_live_deepseek.py` | 带密钥真实 DeepSeek e2e（缺密钥 skip；含 multimodal PNG 图像输入验收） |
| `test_performance.py` | 运行 `benchmarks/perf_gate.py` 的 pytest 入口 |
| `test_snapshots.py` + `snapshots/rule_plans.json` | 规则规划 golden snapshot |
| `test_robodojo_protocol.py` | RoboDojo/XR Harness 42 任务协议、252/6300 排程、SR/Score 聚合、缺口审计（20 项，无仿真/无网络） |
| `test_video_compression.py` | Astra 成对块 SSIM 视觉 token 压缩 vs original 全帧基线（18 项：文章数值复现、贪心配对、局限、重建质量、CLI） |
| `test_real_robot_input.py` | 真机对齐多模态 LLM 输入（28 unit + 2 integration）：图像+q/qd/gripper/TCP、无 oracle、像素反投影、两点三角化 move、push 解析/阶段、非 thinking 预算、校验失败自动修复（legacy strict；prompt-only 越界 target 1 次直接接受）、对齐门慢微调/消融、反思记忆、上一轮 start/end 多视角历史图像输入与 reset 生命周期、最终校验思考模式 + 确定性证据入 prompt（**由 LLM 裁决、无硬否决**）、**过程中不提炼经验（feedback/verify 无 skill_refinement，仅轮末 reflection）**、plan avoid/spatial 仅提示词、holding 阶段保持实测 closedness、真实 DexSuite 标定/controller 冒烟；`tests/conftest.py` 将旧回归默认设为 `LLM_ROBOT_PROMPT_ONLY=0`，prompt-only 专测内设 1 |
| `test_visual_context.py` | Astra 视觉上下文 A/B（5 unit）：original 不变、首帧 full/后续 delta 重建、aligned-block 丢失 vs offset-block 边界保留、多相机 token 账本、reset/非法配置 |
| `test_retry_runner.py` | 任务级重试/空间记忆（7 unit）：默认 50、`verified` 不读仿真、重试预算、外部二元失败反思、失败反思→成功、`keep_memory`、`reflection_helped`、空间避让匹配、402/停滞护栏 |
| `test_session_retry.py` | UI `AgentSession` 任务级自动重试与“重置环境保留技能记忆”（2 unit，fake controller，无 DexSuite/网络） |
| `test_transfer_learning_metrics.py` | 迁移基准纯指标（3 unit）：几何堆叠成功/XY-Z误差、TCP路径/多余横移/方向反转/jerk、arm:gripper解析 |

## 隔离说明

- **Qt 与 Genesis 不得在同进程混合初始化**：Windows 上先初始化 Genesis/OpenGL 再创建
  `QApplication` 会在 Qt teardown 触发原生崩溃；反之 Quadrants 要求首个建场景线程固定。
  因此 UI/worker 的真实 e2e 在**干净子进程**执行，模拟实际桌面启动路径。
- `test_session.py` 的 fake controller 仅用于快速验证线程状态机；真实执行由
  `test_session_integration.py` / `test_ui_e2e.py` 覆盖，不把 mock 当唯一证据。
- 覆盖率统计不追踪子进程，因此报告里 `cli.py` 与 `ui/window.py` 的百分比偏低；
  这是统计口径限制，不是未测试声明；真实入口由上面的 e2e 覆盖。

## RoboDojo / XR Harness 基准（当前不可评分）

`robodojo` 相关测试只验证**协议与审计**，不代表 ActLLM 跑过 RoboDojo：

- `tests/test_robodojo_protocol.py` 锁定 42 任务（12/8/8/6/8）、XR Harness 252-episode
  排程、官方 6,300-episode 排程、0–100 分段 rubric、SR/Score 宏平均以及“4 维 Agent Track
  Avg 不含 Open / XR 页面 Avg 含 Open”两种口径。
- `llm-robot robodojo audit` 对当前仓库给出 **3 met / 3 partial / 9 missing**；
  **0/42 任务可执行、0/252 episode 已运行**，`score_available=false`。
- 严格口径、逐项差距与补课路线见 [docs/ROBODOJO_ALIGNMENT.md](../docs/ROBODOJO_ALIGNMENT.md)。

## 真机对齐的 LLM 输入（robot 模式）

- 有 DeepSeek key 时默认 `LLM_ROBOT_INPUT_MODE=robot`：LLM 只收到 RGB 相机图（`front`/`overhead`/`wrist`）
  + `q`/`qd`/gripper/TCP/time/workspace 与执行反馈；`pick`/`place` 输出 `camera+pixel`，
  由相机标定矩阵反投影执行。prompt/反馈/最终校验均无 `targets`/`objects`/`task_success`。
- `LLM_ROBOT_INPUT_MODE=oracle` 保留旧路径作 A/B；离线规则仍走旧路径。
- 18 项 unit 测试用 scripted 多模态 client 验证输入/解析/planner；2 项 integration 测试加载真实
  DexSuite 标定并跑完整 controller 流程；另有 1 项真实 DeepSeek 多模态图像测试。
- 详细契约、真实 API 烟测结果、160px 反例与剩余差距见
  [docs/REAL_ROBOT_INPUT.md](../docs/REAL_ROBOT_INPUT.md)。
