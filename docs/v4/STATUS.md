RUNNING: A1
- 2026-11-29T00:56:53Z 任务书放好，等待启动。
- 2026-11-29T00:58Z 建分支 evidence-v4（090c793），mini worktree .claude/worktrees/v4，wulab2 /data/weibing/projects/rkv-v4（data、.venv 链到 rank-kv-cache）。
- 2026-11-29T01:00Z A1 核对通过：8B B=96 LRU 1,511,135、Bélády 982,501、访问 32,997,888（analysis_v4.replay 重放与 results_v2/ext/8b_dev 一致）。
- 2026-11-29T01:01Z 8B 补跑启动（tmux wb-rkv-v4-replay8b，239 配置 × 14 篇 × B=96/128，20 进程，nice 10；机器负载 24）。
