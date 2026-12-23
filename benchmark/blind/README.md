# 盲测包（v1.0-rc1）

给 B/C 跑 G0/G1 预测用，**不要**把 `private/qid_map.json` 一起发出去。

## 内容

- `test_public.jsonl`：50 题，只有 `question_id` 和 `question`；
- 题号是 `q_001`–`q_050`，随机顺序，**不暴露 T1/T2**；
- 不含 `category`、`gold_answer`、`gold_evidence`、`gold_year`；
- 原始题号、类别、tags 在 `../private/qid_map.json`，由评测方保管。

## 使用规则

1. 只把 `test_public.jsonl` 交给跑预测的人；
2. 预测输出用 `q_001` 这种题号；
3. 提交 predictions 后先记录 sha256，再释放 `qid_map.json` 用于评分；
4. 评分时用 `qid_map.json` 把 `q_xxx` 映射回原始 `t1_xxx` / `t2_xxx`，再对 `../data/test_gold.jsonl`；
5. 不要用 test 结果回头调阈值或改题。

## 当前统计

- 50 题：T1 39、T2 11；
- 其中 4 道 T1 标记为 ambiguous；
- 11 道 T2 是 controlled document holdout，待 E5 recheck 后冻结。
