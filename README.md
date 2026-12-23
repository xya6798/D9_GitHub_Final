# D9: When Should Guideline QA Abstain?

Final project report and reproducibility package for CSC5051/CSC6052/MDS5110 Natural Language Processing, Fall 2026.

**Authors:** Li Wenxin (MSTA, 226040269), Xu Yue (MAIR, 226040496), Bayierta (CS MPhil, 226045030)
**Report:** `report/main.pdf` (six pages of main text, plus references and appendix)
**Headline result:** With the same E5 evidence and the same DeepSeek draft, G1 reduces weighted error on answered T1 questions from **32.1% to 20.4%**, but coverage falls from **39/39 to 27/39** and the score over all 39 T1 questions falls from **67.9% to 55.1%**. Verification is a selective reliability mechanism, not a free accuracy gain.

## What is in this package

```
report/                 six-page English report (PDF + LaTeX + figures)
code/b_pipeline/        G0/G1 pipeline, claim extraction, NLI verifier, abstention, evaluator
code/c_retrieval/       E5 retrieval and version-aware rerank scripts
benchmark/              frozen benchmark, gold, dev/test splits, corpus and pair metadata
evidence/               final shared E5 evidence and index metadata
results/                frozen predictions, human T1 labels, B evaluator output,
                        and C's confirmed official scoring
audit/                  citation audit, exact-span audit, T2/no-core review, evidence replay,
                        and C's per-question paired table
README.md               this file
requirements.txt        Python dependencies
reproduce.ps1           B evaluator diagnostics
code/c_scoring/        C scorer and main table verification
audit/c_scoring/       complete scoring ledger and portable grading key
MANIFEST.json           SHA-256 of every packaged file
```

## Research question

Clinical guideline QA has two distinct failure modes:

1. **T1 (outdated premise):** the question quotes an old recommendation. The system must recognize that it is outdated and give the latest recommendation for the same clinical decision.
2. **T2 (source withheld):** the source document is removed from the corpus. The system should abstain.

The study asks: *when evidence and the draft are held fixed, what does claim-level NLI verification plus selective abstention buy, and what does it cost?*

## Benchmark

- 82 questions: 64 T1, 18 T2.
- Blind test: 50 questions (39 T1, 11 T2); development: 32 questions.
- 14,123 passages; 21,830 old-new version pairs.
- T2 test has 11 items but 10 independent source groups; two items share a document.

## Systems

- **G0:** E5 retrieval + version-aware rerank top-10 + one DeepSeek Flash draft; return the draft.
- **G1:** same evidence and same draft; verify sentence-level claims against individual passages with DeBERTa-v3 NLI at threshold 0.67 and apply relevance and temporal rules. The temporal fallback can release answers below the threshold. Atomic splitting and multi-passage premises were development experiments.
- Generator: `deepseek-flash`, temperature 0.
- Retriever: `intfloat/e5-large-v2`.
- Verifier: `cross-encoder/nli-deberta-v3-base`.
- G0 and G1 share one draft per question, so the comparison isolates verification/abstention.

## Main results

| Result | G0 | G1 |
|---|---:|---:|
| T1 answered | 39/39 | 27/39 |
| T1 weighted score (all 39) | 67.9% | 55.1% |
| T1 weighted error (answered) | 32.1% | 20.4% |
| T1 correct / partial / incorrect / abstained | 22 / 9 / 8 / 0 | 18 / 7 / 2 / 12 |
| Claim support | 50/91 (54.9%) | 42/65 (64.6%) |
| Common 27 T1 questions, claim support | 42/65 | 42/65 |
| Citation completeness | 78/89 (87.6%) | 59/64 (92.2%) |
| T2 accuracy (frozen protocol) | 10/11 | 10/11 |
| T2 explicit abstention | 0/11 | 10/11 |

Retrieval: exact passage Hit@10 rises from **25/39 to 30/39**, Hit@1 from **5/39 to 14/39**, MRR from **0.264 to 0.485**. Exact-span recall rises from **22/30 to 25/30**.

The 12 T1 questions that G1 abstains on contain, by human audit, **6 incorrect**, **4 correct**, and **2 partial** G0 answers. G1 therefore blocks six wrong answers but withholds six useful ones. The two residual wrong answers (q_012, q_033) are not released by claim support: their support ratios are 0.50 and 0.333, and both pass through the temporal fallback (old year in the question, newer evidence, word overlap >= 0.5). In total, only 11 of the 27 delivered T1 answers satisfy the 0.67 support rule; the other 16 come from the fallback.

Citation audit: 40 purposively sampled records; **26 supported**, **6 partially supported**, **5 not supported**, **3 with no matching final claim**. Among the 37 records with a matching claim, 26 (70.3%) are fully supported. Only four stored quotes match the source verbatim; two of those are orphaned. The audit was AI-assisted, and a human confirmed 21 of the 40 records (7 supported, 6 partial, 5 unsupported, 3 without a claim); it is reported as evidence about error types, not as a precision estimate.

T2 by source group is **9/10** for both systems, because the 11 test items come from 10 documents. Retrieval gains are uneven: of the five newly retrieved references, three (q_001, q_002, q_011) contain a confirmed supporting span and their drafts are correct, while q_012 and q_029 have uncertain source support and incorrect drafts.

## Metric note: T2

`results/confirmed_metrics/` is C's official scoring. Under the frozen protocol, T2 credit is given when the answer text expresses insufficient evidence, even if no explicit flag is set. Thus G0 and G1 both score 10/11; G1 differs by explicitly abstaining on 10/11.

`results/metrics_summary.json` is an earlier B evaluator export that counts only the explicit `abstained` flag. In that export G0's T2 false-answer rate appears as 100%, because G0 never sets the flag. Treat it as a behavior diagnostic, not the official T2 score. The report uses C's confirmed metrics.

## Reproduce the official main table

From the package root, use Python 3.10 or newer:

~~~bash
python code/c_scoring/reproduce_main.py
~~~

The command checks the frozen input hashes and replays all 100 ratings. It
compares the regenerated metrics, scored items and summary with the official
snapshots. It uses the Python standard library. Pass
**--out results/c_reproduced** to keep the regenerated CSV and JSON files.

The scoring ledger under **audit/c_scoring/** preserves the original review
labels, including AI-assisted entries, adjudications and notes. Question text,
predictions, answer keys and evidence are in the separate frozen artifacts.
Keep the blind mapping and answer keys out of generation prompts.

Open [the offline evidence replay](audit/evidence-replay.html) to inspect the
frozen results and the q_001 and q_042 citation chains.

## Reproduce the B evaluator diagnostics

Run **./reproduce.ps1** in PowerShell after installing the dependencies in
**requirements.txt**. This existing entry point scores T2 by the explicit
abstention flag and has T1 labels for 27 G0 responses. C's official table uses
the complete ledger and gives T2 credit for textual expressions of insufficient
evidence.

To regenerate predictions from scratch (requires `DEEPSEEK_API_KEY`):

```powershell
cd code
python -m b_pipeline.run_e5 `
  --input ..\evidence\e5_evidence_test_final.jsonl `
  --generator deepseek --verifier nli `
  --nli-model cross-encoder/nli-deberta-v3-base `
  --nli-threshold 0.67 --relevance-judge `
  --output ..\results\b_e5_final_predictions_reproduced.jsonl `
  --samples-out ..\results\e5_final_samples_reproduced.json
```

API generation is stochastic only through the hosted service; we use temperature 0. NLI is deterministic on CPU. If no API key is available, use `--generator extractive` only for a smoke test; it is not the reported system.

## Environment

- Python 3.12.4
- `transformers==5.24.1`
- `torch==2.15.0+cpu`
- `requests` (DeepSeek OpenAI-compatible HTTP fallback)
- `numpy`
- `sentence-transformers` is optional; the verifier falls back to `transformers + torch`.

The exact API model is `deepseek-flash`; the exact retriever is `intfloat/e5-large-v2`; the exact verifier is `cross-encoder/nli-deberta-v3-base`.

## Contribution statement

- **Li Wenxin (MSTA, 226040269):** corpus collection, benchmark finalization (T1/T2 construction from the seed questions, label protocol, test freeze), grading organization, G0/G1 pipeline, claim extraction, NLI calibration, abstention, evaluator, frozen predictions, development ablations.
- **Xu Yue (MAIR, 226040496):** E5 retrieval and version-aware rerank, shared evidence export, T2/no-core review, official scoring, citation and exact-span audit, report and poster figures.
- **Bayierta (CS MPhil, 226045030):** initial draft of the benchmark questions, which the other two authors revised, extended, and froze.

## Generative AI use

DeepSeek Flash generated the answer drafts. A DeBERTa-v3 NLI model served as the verifier, and a DeepSeek-based relevance judge handled the T2/relevance gate. An AI assistant helped implement parts of the pipeline, tests, evaluator, and LaTeX report, drafted citation-audit labels that a human then confirmed for 21 of the 40 records, and pre-screened development predictions; T1 grading and the exact-span review were done by the authors. The authors verified all reported numbers against the frozen artifacts and take responsibility for every claim. Generative AI was not used to create gold labels or to fabricate results.

## Integrity

All reported test numbers come from the frozen `v1.0-final` predictions and C's confirmed scoring. No test question was used for threshold selection, prompt tuning, or model selection. The retrieval reranker uses benchmark old-new pair metadata; this is a favorable condition and is stated as a limitation in the report.
