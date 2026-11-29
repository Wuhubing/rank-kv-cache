# REPORT：ARIS 管线冒烟测试——在重采集的 dev trace 上重算 score-EMA 的 dev G

## 结论
在 14 篇重采集的 dev 文档上，固定 α=0.5 的 score-EMA（B=96，K=64）得到 **G = 0.2785**（文档 bootstrap 95% CI [0.2741, 0.2827]），和公布的 0.279 相差 **−0.0005**，**满足 ±0.01 的一致性标准**。14/14 篇都好于 LRU。LODO 选参时 14 折都选了 α=0.5，所以 LODO 的结果和固定 α 的结果相同。

**这次是在重采集的 trace 上重放，不是对原始 Colab trace 的精确重放。** 与存档相比，2,352 行（doc × layer × config）中没有一行的 (accesses, compulsory, misses) 三元组完全相同（其中 6 行的 misses 单项相同），因为两次采集时贪心生成的长度在每篇文档上都不一样（见下文"和存档结果的逐行对比"）。所以这次结果说明：同一套模拟器、同样的参数，在对同一组 14 篇 dev 文档重新采集的 trace 上能得到几乎相同的汇总 G；它不能证明原始 trace 上的数字可以逐位重现。bootstrap CI 只反映文档抽样的波动，不反映重采集带来的波动。

## 数字

| | 本次（重采集 trace） | 存档参考（`docs/results/longctx_dev/summary.csv`） |
|---|---|---|
| 文档数 | 14（10 GovReport + 4 QMSum） | 14 |
| 总访问数 | 19,308,800 | 19,556,096 |
| LRU miss rate | 6.037% | 6.026% |
| Bélády miss rate | 3.867% | 3.860% |
| score-EMA α=0.5 miss rate | 5.433% | 5.421% |
| **G（α=0.5）** | **0.2785 [0.2741, 0.2827]** | **0.2790 [0.2740, 0.2839]** |
| 好于 LRU 的文档 | 14/14 | 14/14 |
| LODO 选中的 α | 14 折都是 0.5 | 14 折都是 0.5 |

**和 0.279 的差：−0.00048**（精确值 0.278520590579935 − 0.279）。

其他 α 的固定 G 见 `results/dev_g/dev_g.json` 的 `ema_fixed`。

## 和存档结果的逐行对比（`smoke/compare_ref.py`）
- 按 (doc, layer, config, B=96) 连接，2,352 行（14 篇 × 28 层 × 6 个配置）**没有一行**的 (accesses, compulsory, misses) 三元组完全相同；单项看，misses 有 6 行相同，compulsory 有 18 行相同，accesses 没有一行相同。
- 原因是 trace 本身不同：每篇文档的解码步数都变了（例如 `gov_report/0708…` 原来 613 步，现在 950 步；`gov_report/8ea6…` 原来 873 步，现在 594 步）。相对存档，单篇文档的 LRU miss 数变化范围为 −26.60% 至 +38.25%（最大的是 `gov_report/0708…`：79,686 → 110,163）。
- 汇总以后，LRU、Bélády、EMA 的 miss rate 和存档值都相差不到 0.02 个百分点，G 相差 0.0005。
- 存档的 `misses.csv` 本身验证了汇总代码：运行前审查时 Codex 把 `smoke/dev_g.py` 的汇总逻辑套在存档行上，G 和 CI 逐位等于 `summary.csv`（见 REVIEW.md 第 1 轮）。

## 怎么跑的
- **入口**：`smoke/dev_g.py`（新写的胶水脚本，约 100 行）。模拟直接调用仓库原有的 `efficient_dev.run_doc` → `kvpolicy.simulate`，LODO、pooled G 和 `kp.bootstrap`（2000 次，seed 0，按文档）照搬 `efficient_dev.main` 第 2 步和第 6 步。没有写新算法。只跑 lru、belady、ema:{0.3,0.5,0.7,0.9} 在 B=96 的部分，没有跑 `efficient_dev.py` 的全量网格、学习式模型、差距分析等。
- **trace**：wulab2 `/data/weibing/projects/rank-kv-cache/data/dev/`（只读），14 个 npz。脚本预检：文件内嵌 rid 必须恰好等于 `splits/longctx_v1.json` 的 14 个 dev rid，ranked 形状必须是 `[T, 28, 64]`。trace 元数据：2026-11-25 在 wulab2 RTX 6000 Ada 上采集，Qwen3-0.6B@c1899de、LongBench@5e628be、torch 2.6.0、transformers 4.53.3，page 16，top-K 64。
- **命令**（在 wulab2 `/data/weibing/projects/rkv-aris-smoke/code` 下，tmux 会话 `wb-aris-smoke`）：
  ```
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 /data/weibing/envs/torch/bin/python smoke/dev_g.py \
      /data/weibing/projects/rank-kv-cache/data/dev --out ../results/dev_g --procs 8 --B 96
  # 在 mini 上：
  cd ~/work/rkv-aris-smoke/repo
  python3 smoke/compare_ref.py ../results/dev_g/misses.csv --out ../results/dev_g/compare_ref.csv
  ```
- **运行时长**：36.0 秒墙钟时间（脚本内部计时 35.8 s）（2026-11-29 07:03:56 → 07:04:32 UTC，服务器时间），CPU user 240 s，峰值 RSS 约 0.4 GB。
- **硬件**：**只用了 CPU**（8 个工作进程），没有使用 GPU（`CUDA_VISIBLE_DEVICES` 置空，脚本不导入 torch）。
- **磁盘**：wulab2 上 `/data/weibing/projects/rkv-aris-smoke/` 共约 26 MB（代码副本 26 MB，结果 220 KB）。

## 产出位置
- mini：`~/work/rkv-aris-smoke/results/dev_g/{dev_g.json, misses.csv, compare_ref.csv}`、`results/logs/`
- 代码：分支 `aris-smoke-20261129` 的 `smoke/dev_g.py`、`smoke/compare_ref.py`
- 审查记录：`~/work/rkv-aris-smoke/REVIEW.md`

## 管线本身
实现 → Codex 运行前审查 → wulab2 CPU 运行 → 拉回结果 → Codex 结果审查 → 写报告 → 推送分支，各步都已完成并核验：
- 两轮 Codex 审查都已记录在 `REVIEW.md`（运行前一轮、结果后一轮，都没有 CRITICAL）。
- 分支 `aris-smoke-20261129` 已推到 origin（`git ls-remote origin aris-smoke-20261129` 有输出，见下文最终提交）。
- wulab2 上 `wb-aris-smoke` 会话在程序退出时随之关闭（`tmux ls | grep -c wb-aris-smoke` = 0），没有残留的 `dev_g.py` 进程；本任务没有使用 GPU，`nvidia-smi` 里没有本任务的进程。
