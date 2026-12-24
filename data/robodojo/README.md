# RoboDojo public task rules

`public_rules.json` 是 RoboDojo 官方任务描述与分段评分梯（0–100）的本地快照，来源于
`X-Square-Robot/xr-harness` 仓库的
`xr-cerebellum/cerebellum/platform/launch/robodojo_public_rules.json`
（该文件自身记录 `source=https://robodojo-benchmark.com/leaderboard/detail-description`，
`retrieved_at=2026-11-15T09:00:01Z`）。这里仅用于测试协议对齐与离线审计，不是官方评分器。

- 42 个任务：Generalization 12、Precision 8、Long-Horizon 8、Memory 6、Open 8。
- 其中 4 个任务（`sweep_blocks`、`pour_balls_into_vase`、`put_bottles_into_dustbin`、
  `swap_blocks`）在该公开快照中没有分段评分阶梯，协议层按 0–100 的评测值接受并标记
  `rubric_fallback=true`；正式评测须以 RoboDojo `get_score()` 为准。
- 任务/规则的版权与最新版本归 RoboDojo 团队；此快照仅随对齐测试保留，不做再分发承诺。
