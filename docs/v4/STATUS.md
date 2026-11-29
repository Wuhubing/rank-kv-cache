RUNNING: B5
- 2026-11-29T00:56:53Z 任务书放好，等待启动。
- 2026-11-29T00:58Z 建分支 evidence-v4（090c793），mini worktree .claude/worktrees/v4，wulab2 /data/weibing/projects/rkv-v4（data、.venv 链到 rank-kv-cache）。
- 2026-11-29T01:00Z A1 核对通过：8B B=96 LRU 1,511,135、Bélády 982,501、访问 32,997,888（analysis_v4.replay 重放与 results_v2/ext/8b_dev 一致）。
- 2026-11-29T01:01Z 8B 补跑启动（tmux wb-rkv-v4-replay8b，239 配置 × 14 篇 × B=96/128，20 进程，nice 10；机器负载 24）。
- 2026-11-29T01:32Z A1–A3、A6 的 8B 补跑完成（3346 作业，32 分钟）。主表生成：0.6B 14 个参考值、8B 6 个已有值全部一致（≤0.05 点）。
- 2026-11-29T01:36Z D1（ArkVale 选择器上补归一化幂律）、F2（225 篇查重：检验×调参 0 对重复）完成。
- 2026-11-29T01:41Z 第 1 阶段全部完成（A1–A6、B1–B4、C1、D1、E1–E4、F2、F4）；pytest tests validation：604 passed, 9 skipped；已推送 evidence-v4 @bc504f8。
