# Results

Run completed on the 9,747 matched speech-session examples available after merging the UNGDC RDS corpus and the public Voeten vote mirror. Sessions 1–60 train: 7,104 rows; sessions 61–68 validation: 1,505 rows; sessions 69–74 test: 1,138 rows. The source vote panel ends at session 74, so the planned test sessions 75–77 could not be scored.

| Model | Validation Spearman ρ | Validation MAE | Test Spearman ρ | Test MAE | Test ρ gain over country mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Country mean | 0.501 | 0.154 | 0.543 | 0.142 | — |
| TF-IDF + ridge (α=0.1) | 0.609 | 0.126 | 0.614 | 0.125 | +0.071 |
| RoBERTa-base (4 epochs, max 384 tokens) | 0.574 | 0.125 | 0.625 | 0.112 | +0.083 |

RoBERTa performed best on the test split, but its gain of +0.083 rho did not meet the planned +0.15 target. Both text models beat the country-mean baseline on rho and MAE in this temporal split. This is predictive association, not evidence that speech causes voting behavior. The vote mirror is identified by TidyTuesday as sourced from Voeten's Harvard Dataverse dataset; the Harvard endpoint returned HTTP 403 during this run.

Exact metric JSON is in `results/classical_metrics.json` and `results/roberta_metrics.json`; model artifacts are under `results/`.
