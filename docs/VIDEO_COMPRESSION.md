# 视觉 Token 视频压缩：Original 基线与 Astra 成对块 SSIM

**来源**：[How Does Astra Compress Visual Context? — LMMs-Lab](https://www.lmms-lab.com/posts/openai-visual-token-compression/)
（2026-12-17）。文章通过 126 次 API 调用反推 GPT-6.3 Astra 的视频压缩规则；本文的实现是
**对文章推断的独立复现**，不是 OpenAI 官方规范，也没有调用真实 OpenAI API。

**核心结论**：新增 `astra` 成对 32px 块 RGB-SSIM 压缩算法；原 `original` 全帧路径保留，
两者走同一入口做 A/B。确定性复现得到与文章一致的关键数值（8×512 静止灰帧省 1,220 token；
对齐块 m=2 / 偏移块 m=9，差值 8 token；96→132 的 D=0.04864、96→133 的 D=0.05087）。
真实 DexSuite 相机 8 帧（160×160）上：**240 → 128 token，省 112（46.7%），PSNR 38.27 dB，
但最大像素误差 161**——节省明显，同时存在小变化被丢弃的风险。

> 这是**视觉 token 压缩**（决定送进多模态模型的第二帧保留哪些图像块），不是 MP4/H.264
> 码流编码；`original` 是按文章 `compression=0`（逐帧完整）定义的基线，不是压缩率最高的
> 传统视频编码器。当前 ActLLM planner 仍只消费 state/坐标，本模块尚未接入模型请求；它是
> 可复用的纯 NumPy 实现与对比基准。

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
它不衡量下游任务语义正确性。要声称压缩后任务不受影响，需要接上真实 VLM 或任务评测，
本轮没有做此断言。

**验证**：`tests/test_video_compression.py` 18 项全通过；全量回归 **289 passed in 373.89s**
（含覆盖率；全仓 78.26%，`llm_robot.vision.video_compression` 91%）。日志：
`artifacts/logs/pytest-real-robot-input.log`（最新）、`artifacts/logs/pytest-video-compression.log`。

## 6. 局限与后续

- **这是推断算法，不是官方实现**：文章由 126 次调用反推得出；无法验证真实 OpenAI
  内部 tokenizer/分块/缓存细节；token 数值是文章的估算模型，不是账单数。
- **非真正视频码流**：没有 H.264/AV1 码流、容器、时间戳或解码器；是视觉 token 级 block plan。
- **没有接入当前 ActLLM planner/UI**：planner 目前只使用 state/坐标（见
  [ROBODOJO_ALIGNMENT.md](ROBODOJO_ALIGNMENT.md) R4）；本模块为未来视觉上下文/评测提供
  可复用入口，不改变现有运行路径。原 `original` 策略保留，方便任何后续集成做 A/B。
- **文章所述失败模式已保留**：对齐网格的 64×64 变化整块丢失（m=2）、偏移 1px 才出现轮廓
  （m=9）、两角强行保留；文章中的条纹红点/消失方块等语义级实验未在本轮复刻（需要真实 VLM
  调用）。我们的实测仅量化 token/像素级效果，不宣称语义等价。
- **性能**：纯 NumPy 向量化；合成 4 段 + 真实 8 帧 A/B 共约 0.5 s（不含 DexSuite 捕获），
  真实帧编码约 11 ms（本机 CPU）；不是本模块的主要目标。
- **下一步**：若要把压缩用于真实视觉规划，需将 `encode_frames` 产出接到多模态请求
  （当前 `DeepSeekClient` 仅文本），并在 RoboDojo/视觉任务上对比压缩前后的任务成功率与
  token 成本；同时保留每次压缩计划（kept blocks、阈值）作审计。

## 7. 参考

- LMMs-Lab 文章：<https://www.lmms-lab.com/posts/openai-visual-token-compression/>
  （2026-12-17，作者 Yuwei Niu；文中声称 126 次 API 调用、383 条请求记录、223 条开启压缩可复核记录）
- 文章提到的相近方法：DIVE-Bench 的 Gated Residual Tokenization (GRT)，第 3.2 节；
  本实现未包括 GRT，`original` 是文章 `compression=0` 的完整帧基线。
- 实测文件：[benchmark.json](../artifacts/video_compression/benchmark.json)、
  [benchmark.log](../artifacts/video_compression/benchmark.log)、
  [dexsuite_reach_front_frames.npz](../artifacts/video_compression/dexsuite_reach_front_frames.npz)。
