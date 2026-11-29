RUNNING: L2 (0.6B)
- 2026-11-29T02:23:22Z 任务书放好，等待启动。
- 2026-11-29T02:25:40Z 建分支 learned-ceiling（090c793，从 mechanism-v3 head），mini worktree repo/.claude/worktrees/learn，wulab2 /data/weibing/projects/rkv-learn（data、.venv 链到 rank-kv-cache；venv 已有 torch 2.6/sklearn 1.6，不装新包）。wulab2 负载约 40、无空卡、rkv-v4 在跑 → 全部 CPU。数据：0.6B data/dev（14 篇）、8B data/8b_dev（14 篇）。
- 2026-11-29T02:41:30Z L1 完成：analysis_learn/{features,dataset}.py，测试 tests/test_learn_ceiling.py 15 项全过（因果性、标签与离线最优回放一致、EMA/幂律/LRU 与 kvpolicy 完全一致）。g5（query 走势）不做：记录里没有 query 向量。思考/回答阶段由 json 的 generated 里 </think> 得到。round 0（score EMA 回放）按换出时刻 10% 抽样，0.6B 每篇约 6 万行候选（B=96）。7 折（每折留 2 篇），CPU 训练。
- 2026-11-29T02:41:30Z L2 0.6B 队列启动（tmux wb-rkv-learn-dev，84 个 fold 任务：gbdt、mlp_reg、mlp_cls、gru_reg、gru_cls、set × B96/128 × 7 折；每任务 1 线程，最多 11 个 + 队列进程 = 12，负载 > 44 不启动新任务，每 75 秒最多启动 1 个）。
