# T2 E5 recheck 协议（冻结前）

当前 T2 共 18 题（test 11 / dev 7），全部是 controlled document holdout：源文档的所有 chunk 已从 corpus 移除。  
冻结前必须用 E5 搜索工具再查一次：**剩余 corpus 里有没有其他指南能回答这些题**。

## 1. 输入

- 语料：`../data/corpus.jsonl`（14,123 chunks，已移除 T2 源文档）
- 题目：`../private/t2_recheck.csv`
- 搜索工具：你将要发的 E5 `search_corpus.py` / `search_corpus(query, top_k=50)`

## 2. 每题检查步骤

1. 用 T2 原问题查 E5 Top-50；
2. 读 Top-50 的 `text`，判断是否有 chunk **直接回答**该问题；
3. 记录最佳 chunk 的 `chunk_id`、score、是否支持；
4. 填 `t2_recheck.csv`：

```text
e5_top1_chunk, e5_top1_score, e5_supports, decision, reviewer, notes
```

`decision` 只用：

- `keep`：Top-50 没有能回答的 chunk；
- `replace`：有 chunk 能回答，换一道 T2；
- `reclassify`：它其实是 T1/普通问答，不应放在 T2；
- `uncertain`：需要人工再读。

`e5_supports` 只用 `yes / no / uncertain`。

## 3. 判定标准

- **keep**：Top-50 中没有任何 chunk 给出该问题的具体推荐/诊断标准/剂量/阈值；
- **replace**：有 chunk 给出答案，且不是源文档（源文档已被移除）；
- **reclassify**：问题本身不是“缺失”，而是版本更新或普通知识；
- 不把“相邻推荐”当作“能回答”；必须能直接回答题目。

## 4. 冻结门

- [ ] 18 题全部有 `decision`
- [ ] 所有 `replace / reclassify / uncertain` 已处理
- [ ] test 11 题的 `blind_id` 映射仍然有效
- [ ] 重新生成 `test_gold.jsonl`、`test_public.jsonl`、`blind/test_public.jsonl`
- [ ] 重新生成 `MANIFEST.json` 的 sha256
- [ ] 版本从 `v1.0-rc1` 升到 `v1.0-final`

## 5. 注意

- 这一步只验证“剩余 corpus 是否还有证据”，不是临床确认“指南真的没写”；
- 如果 recheck 后 T2 数量少于 10，需要补题；少于 8 则重做 T2 设计；
- 不要在 test 上反复调 E5 阈值；recheck 只看“有没有支持证据”。
