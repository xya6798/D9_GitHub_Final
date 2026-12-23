$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\code"

Write-Host "Replaying the frozen T1/T2 evaluation..."
python -m b_pipeline.evaluate `
  --predictions ..\results\b_e5_final_predictions.jsonl `
  --gold ..\benchmark\data\test_gold.jsonl `
  --qid-map ..\benchmark\private\qid_map.json `
  --labels ..\results\t1_manual_review_final.csv `
  --verifier nli --nli-threshold 0.67 `
  --out-dir ..\results\eval_reproduced

Write-Host "Done. Compare results\eval_reproduced with results\confirmed_metrics."
Write-Host "Note: the B evaluator counts explicit abstention; confirmed_metrics is the official C scoring."
