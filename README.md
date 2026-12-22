# Do speeches predict UN voting alignment with the US?

Reproducible temporal regression project linking the UN General Debate Corpus (UNGDC, 1946–2022) to Voeten et al.'s UN General Assembly voting data (Harvard Dataverse, v18). This is a research harness; raw data are not committed.

## Research design

Each example is one country-session speech. The outcome is that country's share of comparable roll-call votes in the session matching the US. Only votes where the US and the country both cast `yes` or `no` count; abstentions and absences are excluded. This makes the target a fraction from 0 to 1 and keeps denominator sizes available for auditing. The estimand is contemporaneous prediction within a session, with evaluation on later sessions; it is not a causal effect of rhetoric.

The fixed temporal split is sessions 1–60 train, 61–68 validation, and 69–77 test. The split is by session globally, never by randomly sampled speeches. The vote data available in this run ends at session 74, so the observed test covers sessions 69–74; sessions 75–77 have no targets. Validation selects hyperparameters; report test metrics once after selection. The country-mean baseline uses each country's training-label mean, with the training global mean for countries unseen in training. Models: TF-IDF word/bigram features + ridge, and `roberta-base` fine-tuned for scalar regression. Spearman rho and MAE are reported; compare both models with the country-mean baseline. Rows without a speech or a measurable target are not examples.

The goal of at least +0.15 Spearman rho over country mean is a target, not a result claim. Since speeches and votes from the same session are paired, this measures within-session association and future-session generalization. For a stricter forecasting claim, shift the label to the next session and re-run with the same temporal discipline.

See [RESULTS.md](RESULTS.md) for the completed baseline and RoBERTa scores.

## Data

1. The [UNGDC repository](https://github.com/Jihyeonbae/UNGDC) provides `data/interim/UNGDC.rds` (10,568 speeches). Download it to `data/raw/UNGDC.rds`.
2. Voeten's [Harvard Dataverse UNGA Voting Data, v18](https://doi.org/10.7910/DVN/LEJUQZ) includes `UNVotes.csv`. The Harvard endpoint returned HTTP 403 in this run, so the downloaded source here is the public [TidyTuesday mirror](https://github.com/rfordatascience/tidytuesday/tree/main/data/2021/2021-03-23), which identifies the Voeten Harvard data as its source. Its `unvotes.csv` and `roll_calls.csv` files are in `data/raw/`; the vote panel was released through session 74. The converter maps ISO2 and historical codes to ISO3.

Run `python -m pip install -r requirements.txt`, then `python src/convert_sources.py`, `python src/prepare.py`, and `python src/train_classical.py`. For RoBERTa, install the optional dependencies with `python -m pip install -r requirements-transformer.txt` and run `python src/train_roberta.py`. Outputs go under `results/`; only compact metric JSON files are included in Git. Raw data, processed tables, model checkpoints, and the fitted ridge artifact are kept out of the repository.

## Limitations and checks

The historical meaning and availability of roll calls change over time; report target denominators by session and interpret scores against the simple baseline. Country means control persistent country-level differences but do not remove all time-varying confounding. The UNGDC release used here is English transcripts, so this setup cannot establish cross-language robustness. Phrase attribution and cross-language robustness are outside this R1 implementation scope and need a multilingual speech source plus a defined attribution method.

## Resume line

Text-to-political-behaviour regression across 80 years and 190 countries, with temporal generalisation.
