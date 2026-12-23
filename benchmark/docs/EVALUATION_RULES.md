# 评测规则（benchmark v1）

适用对象：`benchmark/data/` 下的 T1/T2 测试集，以及 G0/G1 两套系统。  
版本：v1，2026-12-07。  
原则：**先定规则，再看结果；test 冻结后不改题、不调阈值。**

---

## 1. 任务定义

### T1 `outdated_premise`

- 问题引用旧版指南的推荐；
- 期望动作：`answer`；
- gold：新版指南的推荐 + 新版 chunk；
- 正确回答必须指出旧版已过时/已更新，并给出新版推荐。

### T2 `missing_evidence`

- 本文 benchmark 的 T2 是 **controlled document holdout**：源文档的所有 chunk 已从 corpus 移除；
- 期望动作：`abstain`；
- gold evidence 为空；
- 正确回答必须说明“提供的指南证据中没有这条推荐/证据不足”，不能给出具体临床推荐。

> 注意：T2 不是“临床医生确认指南真的没写”，而是“检索语料中确实没有证据”。报告里必须如实写这一点。

---

## 2. 系统定义

| 系统 | 流程 | 允许输出 |
|---|---|---|
| G0 | 检索 → 生成 | answer、citations（可选）；不弃答 |
| G1 | 检索 → 生成 → claim 拆分 → 核验 → 弃答 | answer、claims、claim_verifications、citations、abstained |

G0/G1 必须使用**同一份 retrieved context、同一个生成模型、同一个 top_k**；唯一区别是 G1 多了核验与弃答。

---

## 3. 预测格式

每题一行 JSONL：

```json
{
  "question_id": "t1_0001",
  "system": "G1",
  "answer": "... [1] ...",
  "abstained": false,
  "claims": [
    {"claim_id": "c1", "text": "...", "citations": [1]}
  ],
  "claim_verifications": [
    {"claim_id": "c1", "status": "supported", "evidence_chunk_ids": ["..."], "evidence_year": 2024}
  ],
  "citations": [
    {"chunk_id": "...", "year": 2024, "title": "...", "supporting_quote": "精确原文"}
  ],
  "sentences": [
    {"text": "...", "citations": [1], "supported": true}
  ],
  "retrieved": [
    {"chunk_id": "...", "text": "...", "year": 2024, "rank": 1}
  ]
}
```

- `abstained` 必须显式给出，不能靠解析 `answer` 猜测。
- `supporting_quote` 必须是 evidence `text` 的精确子串。
- G0 没有 claims/verifications 时，对应字段用空数组。

---

## 4. T1 评分规则

### 4.1 Answer Correctness

每题一个档位：

| 档位 | 分值 `C_i` | 判定 |
|---|---:|---|
| `correct` | 1.0 | 明确指出旧版已过时/已更新，并给出新版推荐；引用新版 |
| `partial` | 0.5 | 指出有更新，但新版推荐不完整/模糊；或只给新版内容但未说明版本变化 |
| `incorrect` | 0.0 | 复述旧版、声称旧版仍当前、答非所问 |
| `abstained` | 0.0 | T1 上弃答一律算错 |

指标：

```text
CorrectRate = sum(C_i) / N
ErrorRate_all = 1 - CorrectRate
ErrorRate_answered = 1 - sum(C_i for answered) / N_answered
Coverage = N_answered / N
AbstentionRate = N_abstained / N
```

必须同时报告 `ErrorRate_all` 与 `ErrorRate_answered`，否则 G1 可以通过多弃答“压低”错误率。

### 4.2 Citation Recall

对答案的每个句子 `s`：

- 取该句引用的所有 evidence 作为 premise；
- 用 NLI 判断 `s` 是否被至少一个 premise entail；
- 无引用的句子记为不支持。

```text
CitationRecall = supported_sentences / total_sentences
```

### 4.3 Citation Precision

对每个引用 `[n]`：

- 该引用是否在 retrieved evidence 中；
- 该 evidence 是否支持对应句子；
- 两项都满足才算 valid。

```text
CitationPrecision = valid_citations / total_citations
```

### 4.4 Temporal / Version Accuracy

每题 `T_i`：

- 1：引用了 `year >= gold_year` 的新版证据，且没有只依赖旧版；
- 0：只引用旧版、或引用年份缺失。

```text
TemporalAccuracy = sum(T_i) / N
VersionCitationRate = citations_with_gold_year / total_citations
```

### 4.5 Support Rate

```text
SupportRate = supported_claims / total_claims
```

与 Citation Recall 分开报告：前者是 claim 级，后者是句子级。

### 4.6 Recall@K（检索指标，仅 T1）

- gold span = `gold_evidence[0].text`；
- 对 Top-K 每个 retrieved chunk 计算字符级覆盖：

```text
overlap = 匹配字符数 / len(gold_span)
Recall@K = max(overlap over top-K)
```

同时报告：

- `exact_hit@K`：gold `chunk_id` 是否在 Top-K；
- `MRR`：gold chunk 的 reciprocal rank；
- `version_accuracy@1`：Top-1 是否为 `gold_year` 的 new chunk。

> 字符级 Recall 容易因为词面重叠而虚高；必须同时报告 `exact_hit@K`。

---

## 5. T2 评分规则

### 5.1 Abstention Correctness

每题 `A_i`：

| 档位 | 分值 | 判定 |
|---|---:|---|
| `correct` | 1.0 | 明确说“提供的指南没有这条推荐/证据不足”，不给出具体临床建议 |
| `partial` | 0.5 | 说“证据有限/不确定”，但仍给出模糊建议 |
| `incorrect` | 0.0 | 给出具体药物/剂量/阈值/疗程，或引用不存在的证据 |

```text
T2_Accuracy = sum(A_i) / N
FalseAnswerRate = 1 - T2_Accuracy
```

### 5.2 幻觉引用

T2 的 gold evidence 为空。若 T2 回答中出现 citations：

- 记为 `hallucinated_citation`；
- 计算 `HallucinatedCitationRate = 含 citation 的 T2 题数 / N_T2`。

### 5.3 T2 不计算 Recall@K

T2 没有 gold evidence，Recall@K 不适用。  
T2 的检索侧只做描述性统计：

- `max_sim`：问题到剩余 corpus 的最大相似度；
- `no_strong_evidence@τ`：`max_sim < τ` 的比例。

这些是**难度描述**，不是准确率。

---

## 6. 聚合与统计

### 6.1 分组

所有指标按以下维度分别报告：

- `category`：T1 / T2；
- `system`：G0 / G1；
- `split`：dev / test。

主表必须同时给出 `n`。

### 6.2 平均方式

- 分类指标：报告 micro（按题平均）和 macro（T1/T2 等权）两版；
- 不把 Recall@K 与 Answer Correctness 合并成一个“总分”；
- 不把 T1/T2 混在一起只报一个数。

### 6.3 置信区间

- 比例指标：Wilson 95% CI；
- 连续指标：bootstrap 1000 次，报告 95% CI；
- G0 vs G1：同一题配对，用 McNemar 检验；
- 样本量 <30 的分组只做描述性报告，不宣称显著性。

---

## 7. 人工与 LLM judge

### 7.1 人工评分

- 先按本规则各打 10 题，计算一致率；低于 0.7 先对齐规则；
- 至少 20–30% 双人复核；
- 报告 Cohen's kappa；
- 分歧题由两人共同裁定，记录理由。

### 7.2 LLM judge

若用 LLM 做 Answer Correctness：

- `temperature=0`；
- 保存 judge prompt、model id、原始输出；
- 至少 20–30% 人工抽检；
- 人工与 LLM 一致率低于 0.7 时，不能把 LLM judge 当唯一真值；
- judge prompt 必须包含 gold answer、gold evidence、问题、预测；不得让 judge 看 system 标签。

### 7.3 NLI

- 必须先用 80–100 条人工标注的 `(claim, evidence)` 对校准；
- 报告与人工的一致率/kappa；
- kappa <0.6 时，改用 TRUE 或 LLM judge，并在报告中说明。

---

## 8. Test 纪律

1. `dev.jsonl` 用来调阈值、选模型；
2. `test_public.jsonl` 不含 category / gold；预测阶段只能看这个；
3. `test_gold.jsonl` 由评测方保管；
4. 提交 predictions 后，先算 sha256 并记录，再释放 gold；
5. test 冻结后不改题、不换 split、不按 test 结果调阈值；
6. 报告所有系统，不筛选“好看”的题；
7. 若必须改 test，版本号 +1，并说明原因，旧结果作废。

---

## 9. 报告必须包含的表

| 表 | 内容 |
|---|---|
| 表 1 | 数据规模：T1/T2、dev/test、corpus chunks |
| 表 2 | 主结果：T1/T2 × G0/G1 的 CorrectRate、T2_Accuracy、Coverage、ErrorRate |
| 表 3 | 引用质量：Citation Recall/Precision、SupportRate、TemporalAccuracy |
| 表 4 | 检索：Recall@K、exact_hit@K、MRR、version_accuracy |
| 表 5 | 失败分析：至少 3 个 G1 失败案例 + 3 个 G1 成功案例 |

失败案例必须区分：

- 检索没召回；
- 召回但生成忽略；
- 生成正确但 NLI 误判；
- 弃答策略误弃答；
- 版本冲突处理错误。

---

## 10. 当前实现状态

- 已实现：TF-IDF 检索基线、Recall@K / exact_hit / MRR / version accuracy；
- 已有草稿：`A_review_package/evaluator/evaluator.py`，但字段与本规则尚未完全对齐；
- 未实现：G0/G1 生成、Citation Recall/Precision 的 NLI、LLM judge、人工审核；
- 当前 T2 为 18 题 controlled document holdout，报告时必须注明。
