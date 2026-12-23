# B 模块（离线可跑版）

B 负责：G0/G1 回答、claim 拆分、片段核验、分级弃答。  
本目录把不依赖 API/GPU 的部分全部实现，并保留 DeepSeek / DeBERTa 适配器。

## 1. 已实现

| 文件 | 内容 |
|---|---|
| `generator.py` | `ExtractiveGenerator`（离线抽句）、`DeepSeekGenerator`（真实 API 适配器） |
| `claim_extractor.py` | 句子拆分、claim 抽取、citation 解析 |
| `verifier.py` | `LexicalVerifier`（离线）、`NLIVerifier`（DeBERTa 适配器，缺依赖自动回退） |
| `abstention.py` | 分级弃答：无证据 / 无核心 claim 支持 / 最新版矛盾 / 阈值 |
| `pipeline.py` | `answer_question(...)`：G0 只生成；G1 加 claim/verify/abstain |
| `run_mock.py` | 用现有 TF-IDF 检索结果跑 50 题 |
| `run_e5.py` | 直接读 C 的 E5 JSONL，G0/G1 共用 evidence 和 draft |
| `evaluate.py` | T1/T2、Citation、Temporal、Recall@K、Wilson CI、McNemar |
| `tests/` | 16 个单元测试 |

## 2. 接口

```python
from b_pipeline import answer_question, ExtractiveGenerator, LexicalVerifier

out = answer_question(
    question_id="t1_0001",
    question="...",
    evidence=[
        {"chunk_id": "...", "text": "...", "year": 2024, "title": "..."}
    ],
    system="G1",              # "G0" | "G1"
    generator=ExtractiveGenerator(),
    verifier=LexicalVerifier(),
    threshold=0.5,
)
```

输出字段：

```text
question_id, system, question, draft_answer, answer, abstained,
abstention_reason, claims, claim_verifications, citations, sentences,
retrieved, format_compliance, support_ratio, newest_support_ratio, errors
```

## 3. 运行

```bash
# 单元测试
python -m unittest discover -s b_pipeline/tests -v

# 5 题 smoke
python -m b_pipeline.run_mock --limit 5

# 50 题全量 mock
python -m b_pipeline.run_mock

# v1.0-final 正式 E5 跑批（G0/G1 共用 evidence + draft）
python -m b_pipeline.run_e5 `
  --input e5_evidence_test_final.jsonl `
  --generator deepseek `
  --verifier nli `
  --nli-model cross-encoder/nli-deberta-v3-base `
  --nli-threshold 0.67 `
  --relevance-judge `
  --output b_pipeline/outputs/b_e5_final_predictions.jsonl `
  --samples-out b_pipeline/outputs/e5_final_samples.json
```

输出：

- `outputs/b_mock_predictions_smoke.jsonl`
- `outputs/b_deepseek_smoke.jsonl`（5 题 DeepSeek + TF-IDF evidence）
- `outputs/b_tfidf_baseline_predictions_v6.jsonl`（当前基线：T1 全量 temporal 相关性门控 + 严格 T2 相关性弃答）
- `outputs/b_tfidf_baseline_predictions_v5.jsonl`（仅 temporal fallback 二次检查）
- `outputs/b_tfidf_baseline_predictions_v4.jsonl`（T1 时间救援 + 严格 T2 相关性弃答，未做 temporal 二次检查）
- `outputs/b_tfidf_baseline_predictions_v3.jsonl`（较宽松的 T2 judge，保留对照）
- `outputs/b_tfidf_baseline_predictions_v2.jsonl`（仅 T1 时间救援）
- `outputs/b_tfidf_baseline_predictions.jsonl`（修复前基线，保留对照）
- `outputs/t2_manual_review.csv`（q_025/q_031 人工复核记录）
- `outputs/t1_manual_review.csv`（12/39 T1 人工复核记录）
- `outputs/temporal_fallback_review.csv`（12 道 temporal fallback 全量检查）
- `calibration/dev_nli_pairs.jsonl`、`calibration/nli_calibration_report.json`
- `outputs/b_mock_predictions.jsonl`
- `outputs/t2_mock_audit.csv`
- `outputs/t1_review_sample.csv`（12 条 T1 技术复核样例，含 4 条 ambiguous）

## 4. 真实模式

### DeepSeek

```bash
set DEEPSEEK_API_KEY=...
set DEEPSEEK_MODEL=deepseek-flash
python -m b_pipeline.run_mock --limit 5 --generator deepseek
```

`DeepSeekGenerator` 优先用 `openai` 包；装不上时自动用 `requests` 调
OpenAI-compatible `/v1/chat/completions`。DeepSeek 当前可用 model id：
`deepseek-flash`、`deepseek-v4-pro`。

NLI 核验（不需要 `sentence-transformers`，直接用已安装的 `transformers` + `torch`）：

```bash
python -m b_pipeline.run_mock --blind --limit 5 --generator deepseek --verifier nli --nli-model cross-encoder/nli-deberta-v3-base
```

盲测模式输出 `q_001`–`q_050`，不会写回原始题号或 category。

### NLI 校准

```bash
python -m b_pipeline.calibrate_nli --build --model cross-encoder/nli-deberta-v3-base
```

当前 dev 100 对（50 supported / 50 not_supported）在 base 模型上的推荐
`supported` 阈值为 **0.67**：precision 0.9545、recall 0.84、F1 0.8936。
另外加了词面 fallback：NLI neutral 但 claim/evidence 重合度 ≥ **0.8** 时判支持；
该阈值在 dev 50 个负例上为 0 误报。

### 50 题 TF-IDF 基线

```bash
python -m b_pipeline.run_mock --blind --generator deepseek \
  --verifier nli --nli-model cross-encoder/nli-deberta-v3-base \
  --nli-threshold 0.67 --evidence-mode tfidf \
  --output b_pipeline/outputs/b_tfidf_baseline_predictions.jsonl
```

输出记录 `mode = "tfidf_baseline"`，用于和后续 E5 结果区分。

### T1 时间前提救援

G1 在以下条件同时满足时，不再因 claim 未支持而弃答：

- 问题里出现旧年份（如 2009）；
- 检索证据里有更新年份；
- 至少一个核心 claim 与最新证据的词面重合度 ≥ 0.5。

输出字段：`abstention_reason = "temporal_premise_fallback"`、
`temporal_fallback = true`、`temporal_overlap`。

v2（仅时间救援，未做 T2 gate）结果：T1 39 题中 **30 题回答、9 题弃答**；
T2 为 **8 题回答、3 题弃答**。

### T2 相关性弃答

`relevance.py` 用 DeepSeek 判断 ANSWER 是否真的回答 QUESTION。
只对**问题中没有旧年份**的 G1 样本启用，避免误伤 T1：

```bash
python -m b_pipeline.relevance \
  --predictions b_pipeline/outputs/b_tfidf_baseline_predictions_v2.jsonl \
  --output b_pipeline/outputs/b_tfidf_baseline_predictions_v3.jsonl
```

人工复核 `q_025`、`q_031` 后，把 judge 收紧为“部分回答/相关事实也判 false”。
v4（未做 temporal 二次检查）结果：T1 **30 回答 / 9 弃答**；T2 **0 回答 / 11 弃答**。
T2 仍必须在 C 的 E5 recheck 后做最终判定，不能直接写正式报告。

人工复核表：`outputs/t2_manual_review.csv`。

### temporal_premise_fallback 相关性检查

对 12 道 temporal fallback 全部复核，并用 `judge_temporal` 做二次检查：

- 拒绝 3 道：`q_010`、`q_029`、`q_040`，均属于“只给相关事实/旧方案，没给最新推荐”；
- 保留 9 道：6 correct、3 partial；
- 保留部分的严格正确率 **6/9 = 66.7%**。

v5（仅 temporal fallback 二次检查）：T1 **27 回答 / 12 弃答**，T2 **0 回答 / 11 弃答**。

### q_004 的 core_claim_supported 问题

`q_004` 的 claim 被 2004 evidence 支持（NLI 0.81），所以
`support_ratio = 1.0`；但回答的是“治疗延迟 3–6 个月”，不是问题所问的
“2001 年 ALT>2×/中重度肝炎治疗标准是否仍当前”。

这不是 NLI 失败，而是 **claim 支持 ≠ 回答原问题**。现在对所有带旧年份的
G1 回答增加 `judge_temporal`：若回答没有明确说明“仍当前/不再当前/最新推荐”，
则弃答，原因记为 `temporal_answer_question_mismatch`。

v6：T1 **23 回答 / 16 弃答**，T2 **0 回答 / 11 弃答**。
被 temporal 门控拒绝：`q_004`、`q_008`、`q_010`、`q_027`、`q_029`、`q_040`、`q_043`。

### T1 人工复核

按 20–30% 抽样，复核了 12/39 道 T1 回答：

- correct：6
- partial：4
- incorrect：2
- 另有 9 道 T1 弃答，单独计入 abstained

严格正确率 **6/12 = 50%**；correct+partial 为 **10/12 = 83.3%**。
核心支持和 temporal fallback 各 6 题，均为 3 correct / 2 partial / 1 incorrect。
其中 `q_004`、`q_010` 在 v6 已被 temporal 二次检查改为弃答。
复核表：`outputs/t1_manual_review.csv`。

### NLI

```python
from b_pipeline import NLIVerifier
verifier = NLIVerifier()  # transformers 加载 cross-encoder/nli-deberta-v3-base
```

本机没有 `sentence-transformers`，`NLIVerifier` 已改为 `transformers` 加载，
纯 CPU 可跑；缺模型时才回退到 `LexicalVerifier`。

### Evaluator

`evaluate.py` 按 `EVALUATION_RULES.md` 计算 T1/T2、Citation、Temporal、Recall@K：

```bash
python -m b_pipeline.evaluate \
  --predictions b_pipeline/outputs/b_tfidf_baseline_predictions_v6.jsonl \
  --gold benchmark/data/test_gold.jsonl \
  --qid-map benchmark/private/qid_map.json \
  --labels b_pipeline/outputs/t1_manual_review.csv \
  --verifier nli --nli-threshold 0.67 \
  --out-dir b_pipeline/outputs/eval_v6_nli
```

T1 correctness 不臆造；没有 `--labels` 时只报告可自动算的指标。
输出：`metrics.csv`、`metrics_summary.json`，含 Wilson CI 与 McNemar。

### Citation 人工标注包

- `annotation/citation_pairs.jsonl`：100 条 claim-evidence 对，30 条已有人工标签；
- `annotation/citation_review_sample.csv`：30 条分层抽样复核表；
- 人工标签：`supports` / `does_not_support`；
- 当前 30 条：11 supports / 19 does_not_support；
- NLI 与人工一致率 0.8333，Cohen's kappa 0.6606；
- 结果：`annotation/citation_nli_agreement.json`。

### q_004 类生成修复

`DeepSeekGenerator` prompt 已改为：

- 先明确回答 `Yes/No`；
- 只给**同一个具体推荐**的最新替代；
- 不把“治疗时机”当成“治疗标准”；
- 没有替代时说明“未找到更新替代”，不换成相邻推荐。

5 题 smoke：`outputs/b_q004_fix_smoke2.jsonl`。`q_004` 已不再答成
“延迟 3–6 个月”，而是回到 ALT>2×/中重度肝炎治疗标准，判为 partial。
但同一 prompt 让 `q_001` 变成“未找到替代、仍维持 80–110”，和 gold 的
140–180 不一致；说明 prompt 修复只能解决 q_004 类“换推荐”，不能解决
所有 T1 的版本判断，完整 50 题仍需重跑和复核。

## 5. E5 JSONL 入口

`run_e5.py` 直接读取 C 的 E5 JSONL，不读 TF-IDF、gold 或题号映射。
G0/G1 共用同一份 `reranked` 和同一份生成草稿。

```powershell
$env:DEEPSEEK_API_KEY="你的 key"

python -m b_pipeline.run_e5 `
  --input e5_evidence_dev5.jsonl `
  --generator deepseek `
  --verifier nli `
  --nli-model cross-encoder/nli-deberta-v3-base `
  --nli-threshold 0.67 `
  --relevance-judge `
  --output b_pipeline/outputs/b_e5_dev5_deepseek_nli.jsonl `
  --samples-out b_pipeline/outputs/e5_dev5_deepseek_nli_samples.json
```

dev5 结果：G0 5/5 回答；G1 4 回答 / 1 弃答。  
`t2_0002` 被 E5 从 AAP 2016 找到答案，T2 题疑似失效；`t2_0004` G1 正确弃答。

## 6. 重要限制

- `run_mock` 默认仍是 **抽句生成器**；加 `--generator deepseek` 才调用 DeepSeek。
- NLI 默认用 `transformers` 加载 DeBERTa；`sentence-transformers` 未安装不影响。
- `relevance.py` 的 DeepSeek judge 是 LLM 判定，不是临床标注，必须在报告中记录 prompt/model。
- T2 的 v6 结果是 **TF-IDF baseline + LLM judge**，不是 E5 结果；正式 T2 仍需 E5 recheck。
- `t2_mock_audit.csv` 是 B 的预审表，不是最终 T2 审核结论。
- Citation 30 条人工标签已完成；剩余 70 条可继续扩标。
- q_004 prompt 修复只做了 5 题 smoke，尚未重跑完整 50 题。

## 7. 下一步

1. 等 C 的正式 50 题 E5 evidence（当前 `e5_evidence_rc1.jsonl` 可预跑）；
2. 完成剩余 16 题 T2 recheck；
3. 用新 prompt + E5 evidence 重跑 50 题 G0/G1；
4. 用 `evaluate.py` 出正式 `metrics.csv` / `metrics_summary.json`；
5. 完成 T2 recheck 后升 `v1.0-final`。
