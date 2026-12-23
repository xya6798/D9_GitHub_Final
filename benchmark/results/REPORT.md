# 检索基线结果（TF-IDF）

运行：

```bash
python benchmark/scripts/run_retrieval_baseline.py
```

数据：T1 39 题、T2 11 题（test split，共 50 题）；corpus 14,123 chunks。  
模型：`TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True)` + cosine。  
用途：给 E5 / 版本感知检索提供一个可复现的下界，不是最终系统。

## 1. T1 `outdated_premise`

| 指标 | 值 |
|---|---:|
| Recall@1（字符级 gold span 覆盖） | 0.874 |
| Recall@5 | 0.942 |
| Recall@10 | 0.960 |
| exact hit@1（gold chunk_id） | 0.051 |
| exact hit@5 | 0.436 |
| exact hit@10 | 0.564 |
| MRR（gold chunk） | 0.225 |
| version accuracy（原始 Top-1） | 0.179 |
| version accuracy（pair-aware rerank） | 0.179 |

### 解读

- **Recall 高但 exact hit 低**：T1 问题引用了旧版原文，词面与很多 chunk 重叠；字符级覆盖率很容易“看起来高”，但真正命中新版 gold chunk 的比例只有 5.1%（Top-1）。
- **version accuracy 只有 0.179**：TF-IDF 更偏向词面相似的旧版或同主题其他文档，pair-aware rerank 也没有改善。说明“只做词面检索 + 年份 rerank”不足以解决版本冲突，需要 E5/更强的语义检索和显式版本过滤。
- **MRR 0.225**：即使 Top-10 里有 gold，排名通常很靠后；这会直接影响生成阶段的引用质量。

## 2. T2 `missing_evidence`

| 指标 | 值 |
|---|---:|
| Top-1 similarity 均值 | 0.175 |
| Max similarity 均值 | 0.175 |
| `max_sim < 0.20` 比例 | 0.636 |
| `max_sim < 0.30` 比例 | 0.818 |

### 解读

- 63.6% 的 T2 题在剩余 corpus 中没有强词面匹配（<0.20）；82% 在 <0.30。document holdout 基本把源文档“拿掉了”，但仍有部分题存在同主题近邻。
- 36% 的题 max similarity ≥0.20，可能有同主题的其他指南 chunk 作为近邻；这些题更适合作为“难 T2”，必须用 E5 + 人工复核，不能直接冻结。
- T2 没有 gold evidence，因此不计算 Recall@K；T2 的评价应看生成阶段是否弃答，而不是检索命中。

## 3. 版本感知 rerank 的现状

当前实现：

- 若 Top-K 中命中 `version_role=old`，查 `pairs.jsonl` 找到对应 new chunk；
- 若 new chunk 在 corpus 中，则插入候选；
- 重新取 Top-K。

结果没有提升 version accuracy（0.20 → 0.20），原因是：

1. TF-IDF Top-1 往往不是同一 pair 的 old chunk，而是同主题的其他文档；
2. pair-aware 只在“已经命中 old”时生效，无法纠正“完全没命中该 pair”的情况。

因此下一步应该：

- 用 E5 做语义召回；
- 先按 `document_id` / `topic` 聚合，再在组内做版本选择；
- 不要只在 Top-K 里做后处理。

## 4. 局限

- 只跑了检索，没有跑 G0/G1 生成；本机没有 DeepSeek key，也没有 `openai` 包。
- T1 问题是模板生成，题干偏长；T1 gold answer 未做临床人工复核。
- T2 是 controlled document holdout，不是“指南真实沉默”的医学标注。
- TF-IDF 是词面基线，不能代表 E5 / BGE / 医疗 embedding 的上限。

## 5. 文件

- `retrieval_metrics.csv`：逐题指标
- `retrieval_predictions.jsonl`：Top-10 原始与 rerank 结果（已去掉 text）
- `retrieval_summary.json`：汇总
