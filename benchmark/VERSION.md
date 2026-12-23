# Benchmark 版本说明

## 当前版本：v1.0-final（已冻结）

- 总题数：82（dev 32 + test 50）
- T1：64（test 39 / dev 25），其中 4 道 ambiguous
- T2：18（test 11 / dev 7），controlled document holdout
- corpus：14,123 chunks
- pairs：23,600 原始；正式 `pairs.jsonl` 21,830 条，仅保留 new/old 都在 corpus 的配对，已移除 `question` 字段
- blind：50 题，`q_001`–`q_050`，只含题号 + 题面

## v1.0-final 的 T2 变更

E5 recheck 后完成以下替换：

| 题目 | split | 替换为 | 来源 |
|---|---|---|---|
| `t2_0002` | dev | `ten_023574` | `15100103-new-7` |
| `t2_0007` | dev | `ten_021827` | `23667209-new-12` |
| `t2_0008` | dev | `ten_018692` | `38906639-new-16` |
| `t2_0018` | test | `ten_019601` | `25817888-new-14` |

`t2_0014` 保持原题；`t2_0012` 保持原题。

## 同源说明

`t2_0016` 和 `t2_0018` 均来自文档 `25817888`。  
这是 test 内的 same-source group，不是 dev/test 泄漏；正式报告必须注明：

- test T2 有 11 题，但只有 10 个独立来源组；
- T2 指标应补充按来源组聚类的敏感性分析；
- 不得把两道题当作完全独立样本做过度精确的显著性声明。

## 冻结检查

- [x] test_public 50 题，q_001–q_050，无 category/gold
- [x] test_gold / all_items 保留原始题号
- [x] T2 18 题全部完成 E5 recheck
- [x] pairs.jsonl 无 question 字段，且 new/old 都在 corpus
- [x] MANIFEST 的 sha256 与文件一致
- [x] dev/test 无 group 泄漏
- [x] test 冻结后不再改题

## 正式使用

- 盲测文件：`benchmark/blind/test_public.jsonl`
- 版本以 `benchmark/MANIFEST.json` 的 `version` 和 sha256 为准；
- 正式 G0/G1 跑分使用本版本。
