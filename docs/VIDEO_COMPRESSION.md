# 视觉 Token 视频压缩：Original 基线与 Astra 成对块 SSIM

**来源**：[How Does Astra Compress Visual Context? — LMMs-Lab](https://www.lmms-lab.com/posts/openai-visual-token-compression/)
（2026-12-17）。文章通过 126 次 API 调用反推 GPT-6.3 Astra 的视频压缩规则；本文的实现是
**对文章推断的独立复现**，不是 OpenAI 官方规范，也没有调用真实 OpenAI API。

**核心结论**：新增 `astra` 成对 32px 块 RGB-SSIM 压缩算法；原 `original` 全帧路径保留，
两者走同一入口做 A/B。确定性复现得到与文章一致的关键数值（8×512 静止灰帧省 1,220 token；
对齐块 m=2 / 偏移块 m=9，差值 8 token；96→132 的 D=0.04864、96→133 的 D=0.05087）。
真实 DexSuite 相机 8 帧（160×160）上：**240 → 128 token，省 112（46.7%），PSNR 38.27 dB，
但最大像素误差 161**——节省明显，同时存在小变化被丢弃的风险。

**2026-12-25 接入了真实 LLM 输入的 A/B**（`LLM_ROBOT_VISUAL_MODE=original|astra`）：
受控 VLM 问答 original **4/4** 正确、Astra 重建 **3/4** 正确——对齐到 32px 网格的浅灰块被
完全丢掉；真实 DeepSeek API 的 prompt tokens **没有减少**（DeepSeek 无块级 token 缓存），
但 Astra 重建确实造成了可测的感知损失。详见 §6。

> 这是**视觉 token 压缩**（决定送进多模态模型的第二帧保留哪些图像块），不是 MP4/H.264
> 码流编码；`original` 是按文章 `compression=0`（逐帧完整）定义的基线，不是压缩率最高的
> 传统视频编码器。现已接入 real-robot 多模态输入的可选 A/B：`original` 发送完整当前帧，
> `astra` 用上一帧（模型实际看过的重建帧）+ Astra 保留块重建当前帧再发送；默认仍是
> `original`。DeepSeek API 不支持服务端块级 token 复用，因此“理论 token 节省”和“API
> 实际 prompt tokens”必须分开看（§6）。

## 1. 两种策略

| 策略 | 含义 | 保留方式 |
|---|---|---|
| `original`（原基线） | 文章 `compression=0` / 不压缩 | 每帧完整保留；`tokens = N` 块对应 `T(N)`；无损，省 0 |
| `astra`（新算法） | 相邻两帧贪心配对；第一帧完整，第二帧只保留变化块 + 两个对角块 | 32×32 块；RGB 三通道 SSIM 均值；`D=1-mean(SSIM)`；`D > compression` 保留；另加左上、右下两格；`m<N` 才配对 |
| `compare` | 同一份帧同时跑两者并输出 A/B 表 | — |

`original` 是“原来的”完整帧路径，保留作对照；既有 UI/仿真/数据集默认行为未改，本模块是
新增 opt-in 能力（CLI 和 API 明确选择策略）。

## 2. 文章推断算法（`astra`）的精确实现

来源文章 TL;DR 与伪代码，加上第 04–06 节与附录的细节：

1. **从左到右处理**帧序列；只有 `compression > 0` 且相邻两帧 **宽高完全相同**才尝试配对。
   尺寸不同或阈值 ≤ 0 时不配对。
2. **32×32 分格**：右/下不足 32 像素补 **0**；格子按从左上角起的行主序编号；
   `N = ceil(W/32) × ceil(H/32)`。
3. **块差异**：对同一位置的块，分别计算 R/G/B 三个通道的 SSIM
   （8 位色值、总体方差/协方差、`C1=(0.01×255)²`, `C2=(0.03×255)²`），
   `D = 1 - mean(SSIM_R, SSIM_G, SSIM_B)`。
4. **保留集合**：`keep = {左上块, 右下块} ∪ {j | D_j > compression}`（去重）；
   默认 `compression=0.05`。注意是 `>`，不是 `>=`。
5. **贪心配对**：`m = |keep|`。若 `m < N`，把 `(A, B)` 编成
   `full(A) + delta(B, keep)`，跳过两帧；否则只输出 `full(A)` 并前进一帧，
   让 `B` 和下一帧再比较。
6. **token 模型**：`T(m) = floor(6m/5) = floor(1.2m)`；完整帧 `T(N)`。
   一对 baseline 为 `2T(N)`，压缩后为 `T(N)+T(m)`，节省 `T(N)-T(m)`。
7. **落单/尺寸不同**的帧按完整帧计入；最后不足一对的帧也完整计入。
8. **重建（本实现用于质量对比）**：delta 帧保留块取自当前帧，其余块取自配对的第一帧；
   这是为了可视化“token 压缩保留/丢了什么”，不是文章所测 API 的内部解码器。

该算法有一个反直觉的损失：**对齐 32px 网格的均匀变化可能整块低于阈值而消失**；
**两个角格永远保留**（即使变化很小）；**偏移一个像素会露出高差异轮廓**而被保留。

## 3. 本轮新增文件

| 路径 | 内容 |
|---|---|
| `src/llm_robot/vision/video_compression.py` | 纯 NumPy：`astra`/`original` 编码 plan、重建、PSNR/MAE、A/B 报告、合成片段、帧栈加载 |
| `src/llm_robot/vision/__init__.py` | 公开导出 |
| `benchmarks/video_compression_bench.py` | 4 个文章复现片段 + 可选真实 DexSuite 相机捕获；输出 JSON/日志 |
| `tests/test_video_compression.py` | 18 项单测/负例/CLI 测试 |
| `src/llm_robot/vision/visual_context.py` | `VisualContextCompressor`：original/astra 逐相机时间对重建、文章 token 账本、PSNR/PNG/API usage 统计 |
| `benchmarks/visual_context_ab.py` | 真实 DeepSeek VLM QA + real-robot A/B harness |
| `tests/test_visual_context.py` | 5 项 visual-context 单测（original/首帧 full/delta/质量损失/统计/reset） |
| `artifacts/visual_context_ab/{qa_results,robot_results}.json`、`qa_difference.png` | 真实 VLM QA 与机器人 A/B 结果、差异图 |
| `artifacts/video_compression/benchmark.json`、`.log`、`dexsuite_reach_front_frames.npz` | 本轮实测结果与真实帧 |
| `src/llm_robot/cli.py` | 新增 `llm-robot video-compress` |

## 4. 运行方式

```powershell
cd C:\Users\20311\Desktop\actllm
$env:PYTHONUTF8 = '1'

# A/B（默认 compare）— 合成静态 8 帧 512x512
.\.venv\Scripts\llm-robot.exe video-compress --clip static-gray

# 其他文章复现片段
.\.venv\Scripts\llm-robot.exe video-compress --clip moving-square
.\.venv\Scripts\llm-robot.exe video-compress --clip aligned-block
.\.venv\Scripts\llm-robot.exe video-compress --clip offset-block

# 只用新算法 / 只用原基线
.\.venv\Scripts\llm-robot.exe video-compress --strategy astra --out artifacts\video_compression\astra.json
.\.venv\Scripts\llm-robot.exe video-compress --strategy original

# 自带帧栈（N×H×W×3 RGB uint8 的 .npy / .npz；npz 优先键 frames）
.\.venv\Scripts\llm-robot.exe video-compress --frames artifacts\video_compression\dexsuite_reach_front_frames.npz

# 完整 benchmark（含真实 DexSuite 相机 8 帧捕获；需要 DexSuite/Genesis）
.\.venv\Scripts\python.exe benchmarks\video_compression_bench.py --dexsuite --dexsuite-env reach `
  --out artifacts\video_compression\benchmark.json

# 测试
.\.venv\Scripts\python.exe -m pytest tests\test_video_compression.py -q
```

API：

```python
from llm_robot.vision.video_compression import compare_frames, encode_frames

report = compare_frames(frames, compression=0.05)  # frames: list/array of RGB uint8
plan = encode_frames(frames, strategy="astra")     # 或 strategy="original"（原基线）
```

## 5. 实测结果（本机，2026-12-24）

`benchmarks/video_compression_bench.py --dexsuite --dexsuite-env reach`：

| 片段 | 帧/尺寸 | original tokens | astra tokens | 省下 | 比例 | 配对数 | PSNR | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `static-gray`（文章复现） | 8 × 512×512 | 2456 | 1236 | **1220** | 49.7% / 1.987× | 4 | lossless | 0 |
| `moving-square`（红块每次右移 32px） | 8 × 512×512 | 2456 | 1244 | **1212** | 49.3% / 1.974× | 4 | lossless | 0 |
| `aligned-block`（96→132，对齐 32 网格） | 2 × 256×256 | 152 | 78 | **74** | 48.7% / 1.949× | 1 | 32.06 dB | 1.125 |
| `offset-block`（96→132，偏移 1px） | 2 × 256×256 | 152 | 86 | **66** | 43.4% / 1.767× | 1 | 38.07 dB | 0.282 |
| **真实 DexSuite `reach` / `front`** | **8 × 160×160** | **240** | **128** | **112** | **46.7% / 1.875×** | **4** | **38.27 dB** | **0.199** |

- **文章复现校验**：静止灰帧 8×512 的节省 = 4 对 × (307−2) = **1220 token**，与文章实测节省
  完全一致（文章整请求 3008→1788 含 prompt/工具开销，本表只算文章推断的视觉 token 模型，
  所以绝对基线是 2456 而不是 3008）；96→132 D=`0.0486368`，96→133 D=`0.0508704`；
  对齐块 `m=2`（只剩两角，省 74），偏移块 `m=9`（7 个变化块 + 2 角，省 66，差 **8**）。
- **真实 DexSuite 帧**：每对的第二帧都只保留两个角块（其余块 SSIM 差低于 0.05），
  故 8 帧省 46.7%；重建 PSNR 38.27 dB（每对第二帧 33.77–37.22 dB），但
  **最大像素误差 161**、MAE 0.199。高 PSNR 来自绝大多数未变背景，小面积变化仍可能丢失；
  这正是文章第 05–06 节“对齐变化/小点消失”的局限在真实相机画面上的体现。
- 真实帧保存在 `artifacts/video_compression/dexsuite_reach_front_frames.npz`，可用
  `llm-robot video-compress --frames ...` 复算；结果全文见 `benchmark.json`（含每帧
  kept blocks、模式、PSNR/MAE）。第 1/2 帧的原始、重建与误差对照图：
  [dexsuite_pair_demo.png](../artifacts/video_compression/dexsuite_pair_demo.png)。

**质量口径说明**：PSNR/MAE 是对“保留块 + 丢弃块从第一帧复制”的重建计算的像素级指标；
它不衡量下游任务语义正确性；真实 VLM 受控问答与机器人 A/B 见 §6（受控 QA 已复现
`aligned-block` 的语义丢失）。

**验证**：`tests/test_video_compression.py` 18 项 + `tests/test_visual_context.py` 5 项全部通过；
拉取最新后全量收集 407 项，带覆盖率运行 **405 passed, 2 failed in 382.84s**（2 个 failed 为
OpenGL 清理 flake，单独重跑通过；全仓 79.81%，12784 statements；
`llm_robot.vision.video_compression` 91%、`vision/visual_context.py` 97%）。日志：
`artifacts/logs/pytest-retry-reflection-final.log`（最新）、`artifacts/logs/pytest-video-compression.log`。

## 6. 接入真实 LLM 输入的 A/B 实验（2026-12-25）

新增 `vision/visual_context.py`（`VisualContextCompressor`）和
`benchmarks/visual_context_ab.py`，把 Astra 接进 real-robot 多模态输入的可选 A/B：

- `LLM_ROBOT_VISUAL_MODE=original`（默认）：每次发送当前三路完整帧。
- `LLM_ROBOT_VISUAL_MODE=astra`：每个相机维护“模型上一次实际看到的帧”（重建帧，
  不是隐藏真值）；本次当前帧与它做 Astra 配对，保留块取当前帧、其余块复制上一帧，
  形成**重建后的当前帧 PNG** 再发送；第一次/尺寸变化仍发完整帧。
- 压缩计划、kept blocks、PSNR/MAE、文章模型的 T(m) token 数、PNG 字节数都记录在
  `controller.visual_summary()`（`agent-run` 输出里也有 `visual_compression`；
  API 的 `usage` 在实验脚本中单独记录）。
- 运行：

```powershell
# QA + 机器人 A/B（真实 DeepSeek；一次约 3 分钟）
.\.venv\Scripts\python.exe benchmarks\visual_context_ab.py
# 只跑受控视觉问答 / 只跑机器人任务
.\.venv\Scripts\python.exe benchmarks\visual_context_ab.py --skip-robot
.\.venv\Scripts\python.exe benchmarks\visual_context_ab.py --skip-qa --envs reach pick_place
# 单条 agent 用 Astra 输入
.\.venv\Scripts\llm-robot.exe agent-run "Move the TCP to the red target marker." --env reach `
  --mode deepseek --visual-mode astra --out artifacts\visual_context_ab\reach_astra_run.json
```

### 6.1 受控 VLM 问答：original 4/4 vs Astra 3/4

每个 case 发送 `[参考帧, 当前帧]`；astra 的“当前帧”是重建帧。问题只问当前帧里指定信号
是否存在/中心像素。结果 `artifacts/visual_context_ab/qa_results.json`：

| case | original | Astra 重建 | PSNR | 文章 token（baseline→astra，省） | 真实 API prompt tokens（orig / astra） | PNG 字节 orig / astra |
|---|---|---|---:|---:|---:|---:|
| `aligned-block`（96→132 对齐 32px 块） | ✅ yes `[64,64]` | ❌ **no**（方块整个消失） | 29.05 dB | 152→78，省 74（48.68%） | 586 / 586 | 810 / 778 |
| `offset-block`（96→132 偏 1px） | ✅ yes `[64,64]` | ✅ yes `[64,64]`（模型注意到“lower-right notch”） | 35.06 dB | 152→86，省 66（43.42%） | 586 / 586 | 810 / 834 |
| `moving-square`（红块右移 32px） | ✅ yes `[44,272]` | ✅ yes `[44,272]` | lossless | 614→311，省 303（49.35%） | 536 / 536 | 2038 / 2038 |
| 真实 DexSuite `reach` front 帧 0→3 | ✅ yes `[78,90]` | ✅ yes `[78,90]` | 56.12 dB | 60→34，省 26（43.33%） | 546 / 546 | 18522 / 18478 |

**结论**：`aligned-block` 正是文章预测的失败模式——D(96,132)=0.0486368 < 阈值 0.05，
变化块低于阈值被丢弃，重建后 VLM 从“有浅灰方块”变成“均匀灰背景”；偏移 1px 时部分块
进入保留集（9 块），重建仍有缺口（offset 方块中心的 D=0.0486 同样被丢，保留的是边界环），
VLM 仍答对但注意到缺口；红块移动与真实 reach 小目标保留、答案不变。
差异图：[qa_difference.png](../artifacts/visual_context_ab/qa_difference.png)。

**真实 API tokens**：4 个受控 case 的 `prompt_tokens` 在原/压缩之间**完全相同**
（586/586、536/536、546/546）。DeepSeek 的 `prompt_cache_hit_tokens` 是普通前缀缓存
（例如重复的系统提示/参考帧），不是 Astra 的块级 token 复用。也就是说：
**文章模型下省 43–49% 视觉 token；DeepSeek 当前 API 下实际不省 token**。

### 6.2 真实机器人 A/B（每格 1 trial，stochastic）

`benchmarks/visual_context_ab.py --skip-qa --envs reach pick_place`，结果
`artifacts/visual_context_ab/robot_results.json`；每格新 controller、`seed=0`、
`camera_size=240`、真实 `deepseek-flash`：

| env / mode | task_success | verified | steps / replans | 用时 | 文章 token baseline→sent（省） | delta 帧 / PSNR | PNG sent / original | API prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reach` / original | ✅ | ✅ | 1 / 0 | 23.18s | 684→684（0%） | 0 / – | 338246 / 338246 | 9580 |
| `reach` / astra | ✅ | ✅ | 1 / 0 | 10.97s | 684→321（**省 363，53.07%**） | 6 / 43.53 dB | 339396 / 338246 | 9596 |
| `pick_place` / original | ❌ | ✅ | 4 / 1 | 26.84s | 2280→2280（0%） | 0 / – | 1137754 / 1137754 | 43349 |
| `pick_place` / astra | ❌ | ✅ | 3 / 1 | 25.04s | 2052→767（**省 1285，62.62%**） | 24 / 40.99 dB | 1022891 / 1015545 | 37930 |

- `reach`：两模式都 `task_success=True`、`verified=True`，单 trial 下**压缩未造成可见任务差异**；
  Astra 把 3 相机多轮中的 6 帧做成 delta，文章模型省 53%，重建 PSNR 43.53 dB。
- `pick_place`：两模式该次 trial 的仿真 `task_success` 都是 False（`verified=True` 是视觉判断），
  属于对齐/物理随机性；**不能据此比较压缩好坏**。astra 这次步数/调用更少，因此 API prompt
  tokens 低 12.5% 是**调用次数与上下文长度混杂**，不是压缩本身省 token。
- `reach` 的 API prompt tokens 近乎相同（9580 vs 9596，+0.17%），`completion_tokens` 有随机
  差异（173 vs 311）；PNG 字节在 astra 下反而略高（+0.34% / +0.72%）。

**一句话**：Astra 的“理论视觉 token 节省”在真实机器人输入上可达 43–63%，重建 PSNR 41–44 dB；
但 DeepSeek API 没有块级 token 缓存，**真实 prompt tokens 不因此下降**；受控 QA 证明它确实
会丢掉对齐网格内的细小变化（4/4→3/4），其他测试 case 和 reach 任务仍保持正确。
因此 `original` 继续是默认；`astra` 作为可选实验模式保留，每帧 kept blocks/质量/token/API usage
均已落盘可审计。

## 7. 局限与后续

- **这是推断算法，不是官方实现**：文章由 126 次调用反推得出；无法验证真实 OpenAI
  内部 tokenizer/分块/缓存细节；token 数值是文章的估算模型，不是账单数。
- **非真正视频码流**：没有 H.264/AV1 码流、容器、时间戳或解码器；是视觉 token 级 block plan。
- **已接入可选 A/B，但 DeepSeek 没有服务端块级 token 缓存**：`astra` 只能发送重建后的
  完整 PNG 来模拟压缩感知；文章模型 token 是估算值，**真实 API prompt tokens 不降**
  （受控 QA 586 vs 586 等；机器人 A/B 的 token 差被调用次数混杂）。默认 `original`；
  真要让压缩省真实 token，需要后端支持块级缓存/稀疏视觉 token 协议。
- **文章失败模式已用真实 VLM 复现**：对齐网格 64×64 块丢失（`aligned-block`：原本正确
  指向 `[64,64]` → 重建后回答“无方块”）；偏移 1px 的边界环保留但中心块也丢失
  （模型注意到缺口仍答对）；`moving-square`、真实 `reach` 红点保留。单 trial、4 个 QA
  case，不是统计显著性结论。
- **性能**：纯 NumPy 向量化；合成 4 段 + 真实 8 帧 A/B 共约 0.5 s（不含 DexSuite 捕获），
  真实帧编码约 11 ms（本机 CPU）；不是本模块的主要目标。
- **下一步**：在支持块级/稀疏视觉 token 的后端上做同协议 A/B；扩大机器人 trial 数并
  加入 `pick_place`/`stack` 的配对统计；对 `aligned-block` 类低对比变化保留更小阈值或
  自适应阈值。R4 的 RoboDojo 运行时/双臂差距仍独立保留。

## 8. 参考

- LMMs-Lab 文章：<https://www.lmms-lab.com/posts/openai-visual-token-compression/>
  （2026-12-17，作者 Yuwei Niu；文中声称 126 次 API 调用、383 条请求记录、223 条开启压缩可复核记录）
- 文章提到的相近方法：DIVE-Bench 的 Gated Residual Tokenization (GRT)，第 3.2 节；
  本实现未包括 GRT，`original` 是文章 `compression=0` 的完整帧基线。
- 实测文件：[benchmark.json](../artifacts/video_compression/benchmark.json)、
  [benchmark.log](../artifacts/video_compression/benchmark.log)、
  [dexsuite_reach_front_frames.npz](../artifacts/video_compression/dexsuite_reach_front_frames.npz)。
