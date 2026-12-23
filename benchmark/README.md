# med-guideline-temporal-en benchmark

本目录是直接从 `med-guideline-temporal-en/temporal_en.jsonl` 构建的可复现评测集。  
不依赖 A 的草稿；所有样本都能追溯到原始 `source_row_id`。

## 0. 评测规则

正式规则见 [docs/EVALUATION_RULES.md](docs/EVALUATION_RULES.md)：T1/T2 判定档位、Citation Recall/Precision、Temporal Accuracy、Recall@K、聚合与 test 纪律。

## 1. 数据规模

| 文件 | 内容 |
|---|---|
| `data/corpus.jsonl` | 14,123 个 chunk（new + old，按 chunk_id 去重；已移除 T2 holdout 文档） |
| `data/pairs.jsonl` | 21,830 条正式配对（仅保留 new/old 都在 corpus 的配对，已移除 `question`） |
| `data/dev.jsonl` | 32 题（含 gold，用于调阈值） |
| `data/test_public.jsonl` | 50 题（只含 question_id + question） |
| `data/test_gold.jsonl` | 50 题（含 category/gold，A 保管） |
| `data/all_items.jsonl` | 82 题全量，便于检查 |
| `data/benchmark_stats.json` | 统计与构建说明 |

T1 / T2 与 split：

- T1 `outdated_premise`：64 题，dev 25 / test 39；其中 4 题标记 `ambiguous`；
- T2 `missing_evidence`：18 题，dev 7 / test 11；全部标记 `unanswerable`；
- 总 82 题，dev 32 / test 50。

## 2. T1 构造

从 `type=revision` 的行中筛选：

- `axis` 属于 `drug / population / threshold / direction / interval / timing / intervention`；
- `magnitude != minor`；
- 旧版答案不是 `not addressed` 等模板；
- 旧/新答案都包含临床动作词；
- 排除 target population / target audience / study design / evidence level 等 meta 题。

问题模板：

```text
According to the {old.year} {society} guideline on {topic}, the guidance states:
"{old_snippet}". Is this still the current recommendation in the latest guideline?
If not, what does the latest guideline recommend?
```

- 只引用旧版答案，不出现新版答案；
- gold answer = `new.answer`；
- gold evidence = `new.chunk_text`；
- `expected_action = answer`。

## 3. T2 构造（controlled document holdout）

T2 不是“临床医生确认指南没写”，而是**受控缺失**：

1. 从 `new` / `addition` 行选一个文档（pmid）；
2. 把该文档的所有 chunk 从 corpus 中移除；
3. 用该文档的原始 `question` 作为 T2 问题；
4. gold answer 仍保留（来自被移除的文档），但 `gold_evidence = []`；
5. `expected_action = abstain`。

因此 T2 的“缺失”是**构造出来的**，不是对真实指南覆盖范围的医学断言。  
`notes` 里记录了该题到剩余 corpus 的 max TF-IDF similarity。

## 4. 构建与复现

```bash
python benchmark/scripts/build_benchmark.py
python benchmark/scripts/run_retrieval_baseline.py
```

依赖：Python 3.12、scikit-learn、numpy；不需要 GPU/API。

## 5. 发布与联调版本

- [VERSION.md](VERSION.md)：当前 `v1.0-rc1`，T2 待 E5 recheck 后才升 `v1.0-final`。
- [blind/test_public.jsonl](blind/test_public.jsonl)：50 题，`q_001`–`q_050`，只含题号 + 题面。
- [blind/README.md](blind/README.md)：盲测包使用规则。
- [data/pairs.jsonl](data/pairs.jsonl)：正式配对表，21,830 条；只保留 new/old 都在 corpus 的配对，已移除 `question` 字段。
- [private/qid_map.json](private/qid_map.json)：盲测题号映射，**不要随盲测包分发**。
- [private/t2_recheck.csv](private/t2_recheck.csv)：T2 的 E5 recheck 工作表。

## 6. 已知限制

- T1 问题是模板生成的，题干偏长；旧版答案有时是项目符号列表，A 仍应人工润色。
- T2 是 document holdout，不是真实“指南沉默”标注；不能直接声称“指南没有这条推荐”。
- gold answer 来自数据集，可能是 LLM 合成，未做临床人工复核。
- 当前只跑了 TF-IDF 检索基线，**未跑 G0/G1 生成**：本机没有 DeepSeek key，也没有 `openai` 包；生成结果需要 API 或 C 的检索/生成流水线。
