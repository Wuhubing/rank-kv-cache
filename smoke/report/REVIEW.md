# REVIEW：ARIS 冒烟测试的 Codex 审查记录

审查者：Codex MCP（`mcp__codex__codex`，model gpt-6-astra，reasoning xhigh，read-only sandbox，cwd=repo）

## 第 1 轮：运行前审查（2026-11-28，Codex thread 01a22619-772c-7d33-975b-6a55ee706c4a）

**送审内容**：入口选择（新胶水 `smoke/dev_g.py` 复用 `efficient_dev.run_doc`，只跑 lru / belady / ema:{0.3,0.5,0.7,0.9} @ B=96，再按 `efficient_dev.main` 的 LODO 和第 6 步 pooled G + `kp.bootstrap` 汇总）、参数（B=96、α=0.5、K=64、14 篇 dev）、trace 来源（wulab2 `rank-kv-cache/data/dev`，2026-11-25 在 RTX 6000 Ada 上重采集，不是 README 当时的 Colab L4 trace）。

**结论**：入口合适，没有 CRITICAL。Codex 把脚本的汇总代码套在仓库里存档的 `docs/results/longctx_dev/misses.csv` 上跑了一遍，G = 0.2790366633538789、CI [0.27399, 0.28394]，14 折 LODO 都选 α=0.5，和 `summary.csv` 逐位一致。说明 G 的公式、LODO 选法（含 tie 规则）、bootstrap（2000 次、seed 0、按文档）都和原始计算相同。`ScoreEMA` 默认 `mode="all"`、`signal="z"`，和 §9.3 的定义以及当时的实现一致。

| # | 级别 | 意见 | 处理 |
|---|---|---|---|
| 1 | MAJOR | 主比较用的是 LODO，计划问的是固定 α=0.5；在重采集的 trace 上 LODO 可能选到别的 α | 已改：主结果 = `ema_fixed["ema:0.5"]`，输出 `diff_vs_reference` 和 `within_tolerance_0.01`；LODO 及其选择作为次要结果保留 |
| 2 | MINOR | 只检查文件个数，没检查文件里的 rid 是否就是 14 篇 dev，也没检查 K=64 | 已改：预检要求文件内嵌 rid 恰好等于 `splits/longctx_v1.json` 的 14 个 dev rid，ranked 形状为 `[T,28,64]` 且无填充 |
| 3 | MINOR | `--B` 可以改成别的值，但仍和 B=96 的参考值比较；G 缺少分母为 0 的保护 | 已改：`--B` 限定为 96；G 加了分母为 0 的保护 |
| — | 建议 | 和 0.279 比较可以作为数值一致性检查，但不能写成"对原始 trace 的精确复现"；建议按 (doc, layer, config, B) 和存档的 misses.csv 逐行对比 accesses / compulsory / misses | 采纳：新增 `smoke/compare_ref.py`，报告用 Codex 建议的措辞 |

## 第 2 轮：结果后审查（2026-11-28，同一 Codex thread）

**送审内容**：`results/dev_g/dev_g.json`、`compare_ref.csv`、运行日志、`REPORT.md` 初稿、当前版本的 `smoke/dev_g.py` 和 `smoke/compare_ref.py`。要求核对报告里每个数字、检查有没有说过头、脚本里还有没有会影响结果的 bug。

**结论**：没有 CRITICAL，也没有会影响结果的脚本 bug。Codex 用 `misses.csv` 独立重算了全部字段，和 `dev_g.json` 逐位一致：G = 0.278520590579935，CI [0.27409, 0.28268]，和 0.279 的差 −0.000479，在 ±0.01 内；14/14 篇好于 LRU；14 折 LODO 都选 0.5。2,352 个键唯一且完整，`compare_ref.csv` 的 84 行和独立汇总一致。主要解读（重采集 trace 上数值一致，不等于原始 trace 的精确复现；CI 只反映文档抽样，不反映重采集波动）判定为正确。

| # | 级别 | 意见 | 处理 |
|---|---|---|---|
| 1 | MAJOR | 初稿"管线本身"一节在第二轮审查归档、推送核验、远端清理核验之前就宣称整条链跑通；"MCP 超过 2 分钟"一句在产出文件里没有证据 | 已改：该节改为逐项列出已核验的证据（REVIEW 两轮、`git ls-remote` 输出、`tmux ls` 计数为 0、无残留进程、未用 GPU），在这些都核验后才写"已完成"；MCP 耗时一句从报告中删除，只在给用户的总结里作为观察提及 |
| 2 | MINOR | "miss 数没有一行对上"不准确：完整三元组没有一行相同，但 misses 单项有 6 行、compulsory 有 18 行相同；"独立重采"容易被理解为独立的文档样本 | 已改为"三元组没有一行相同（misses 单项 6 行相同）"，"独立重采的 trace"改为"对同一组 14 篇 dev 文档重新采集的 trace" |
| 3 | MINOR | 单篇 LRU miss 差异写成 ±30%，实际为 −26.60% 至 +38.25% | 已改（提交审查前我已自查改成"最多 38%"，现按审查意见写成完整区间） |
| 4 | MINOR | 报告里本地对比命令的路径从仓库根目录运行会找不到文件 | 已改为 `cd ~/work/rkv-aris-smoke/repo && python3 smoke/compare_ref.py ../results/dev_g/misses.csv --out ../results/dev_g/compare_ref.csv` |
| — | 说明 | trace 元数据里的版本号和 wulab2 磁盘占用不在送审文件中，Codex 无法独立确认 | 这两项来自我在 wulab2 上直接查看 trace 的 json 元数据和 `du -sh` 的输出（见会话记录），报告中按原样保留 |

不需要重新运行模拟，只需修改报告。
