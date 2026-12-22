# Research report: Do UN speeches predict voting alignment with the US?

## Aim

This project tests whether the text of a country's annual UN General Debate speech predicts how often that country votes the same way as the United States in that General Assembly session. The design compares two text models with a country-mean baseline and evaluates on later sessions. The intended question is predictive: it does not estimate whether a speech causes a vote.

## Data sources and access

The speech source is the [United Nations General Debate Corpus](https://github.com/Jihyeonbae/UNGDC), whose `UNGDC.rds` export contains 10,568 speeches, with ISO3 country codes, session, year, and transcript text. The RDS file was downloaded and converted to CSV for the Python pipeline.

The intended roll-call source is Voeten, Strezhnev, and Bailey's [UN General Assembly Voting Data, v18](https://doi.org/10.7910/DVN/LEJUQZ). Harvard Dataverse returned HTTP 403 from this environment, so I used the public [TidyTuesday data mirror](https://github.com/rfordatascience/tidytuesday/tree/main/data/2021/2021-03-23), which identifies Voeten's Dataverse data as its source. Its vote and roll-call files were joined by roll-call ID to add session numbers. This source ends at session 74; direct byte-for-byte comparison with the Dataverse v18 file was not possible.

The mirror supplied 869,937 country-vote rows. Country codes were converted from ISO2 to ISO3, with explicit mappings for several historical entities and a few unlabelled country-code rows. The resulting vote panel was joined to speeches by ISO3 country code and UNGA session. The US was removed from the modeling panel because its self-agreement outcome would always equal 1.

The final panel has 9,747 country-session examples: 7,104 train rows, 1,505 validation rows, and 1,138 test rows. The speech source runs through session 77, but voting labels are available only through session 74. Thus the planned test range of sessions 69–77 is observed only for sessions 69–74.

## Outcome definition

For each country and session, the target is the fraction of comparable roll-call votes in which the country and the US both voted `yes` or both voted `no`. Abstentions, absences, and non-membership are excluded from the numerator and denominator. The outcome ranges from 0 to 1; the number of comparable votes is retained with each row so thin targets can be audited.

This definition was chosen to compare like-for-like substantive votes and avoid treating an abstention as disagreement with either a yes or no vote. It also means the target summarizes only roll calls where both countries participated with a binary vote. Differences in the number and type of roll calls across sessions remain a source of variation.

## Split and baseline decisions

The split is chronological and global: sessions 1–60 train, 61–68 validate, and 69–77 test by design. Randomly splitting country-session rows would put future sessions in training and allow the model to benefit from time-specific language or voting patterns. Validation sessions select model settings; the test range is reserved for the final comparison.

The country-mean baseline predicts each test or validation row using that country's average training alignment. For a country absent from training, it uses the overall training mean. This is the main control because a model can appear successful simply by inferring a country's persistent voting position from its speech. The baseline measures how well country history alone predicts later alignment.

The label is contemporaneous: speech and voting outcome come from the same session. The global test split evaluates transfer to later sessions, but it is not a forecast made before that session's votes occur. For a forecasting claim, the target should be shifted to the next session.

## Models and fitting

**TF-IDF plus ridge.** Text was represented with word unigrams and bigrams, a minimum document frequency of 3, and a 100,000-feature cap. Ridge penalties `α ∈ {0.1, 1, 10, 100}` were compared on validation Spearman rho, with MAE used as a tie-breaker. The selected value was `α = 0.1`. These sparse features provide a practical lexical baseline that is fast to fit and easier to inspect than a neural model.

**RoBERTa-base.** `FacebookAI/roberta-base` was fine-tuned as a scalar regression model for four epochs, with maximum input length 384 tokens, learning rate `2e-5`, seed 17, batch size 4, gradient accumulation of 4, and weight decay 0.01. The checkpoint with the lowest validation loss was retained. Predictions were clipped to [0, 1] before scoring because the target is a fraction. A 384-token limit made GPU training practical, but it means later parts of longer speeches were not represented.

**Metrics.** Spearman rho measures ranking agreement between predictions and observed alignment; MAE measures average absolute error on the target's 0–1 scale. Spearman is the primary comparison metric because the stated goal was a rho gain over the country baseline.

## Results

| Model | Validation ρ | Validation MAE | Test ρ | Test MAE | Test ρ gain vs country mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Country mean | 0.501 | 0.154 | 0.543 | 0.142 | — |
| TF-IDF + ridge | 0.609 | 0.126 | 0.614 | 0.125 | +0.071 |
| RoBERTa-base | 0.574 | 0.125 | **0.625** | **0.112** | **+0.083** |

RoBERTa had the best test metrics, but its rho improvement of 0.083 did not reach the planned 0.15 target. It improved both rho and MAE over the country-mean baseline on these held-out sessions. Exact results are stored in `results/classical_metrics.json` and `results/roberta_metrics.json`.

## Interpretation and limitations

The results support a limited claim: speech text contains information associated with contemporaneous US voting alignment in later sessions, and RoBERTa performed modestly better than the country-mean baseline on this split. They do not establish that diplomatic rhetoric changes votes.

The country-mean comparison is a useful control, but it does not prove that the text models use session-specific rhetorical content. Speeches can reveal country identity, and the model may infer persistent national alignment from that identity. A stronger test would evaluate residualized alignment after subtracting country means, or hold out entire countries in a separate generalization analysis. Session-level changes in roll-call availability and agenda can also affect the target.

Only English UNGDC transcripts were used, so cross-language robustness is untested. Phrase attribution was not part of this run. Results also cover only sessions 69–74 in the test period because of the vote-source endpoint. The v18 mirror provenance is documented, but the original Dataverse download should be retried when access is available.

## Reproduction

From the project directory, use the Python environment and dependencies described in `requirements.txt` and `requirements-transformer.txt`. The main steps are:

1. `python src/convert_sources.py` converts the speech RDS and normalizes the mirrored vote files.
2. `python src/prepare.py` builds `data/processed/panel.csv` and reports merge coverage and vote-denominator summaries.
3. `python src/train_classical.py` fits the baseline and TF-IDF ridge model.
4. `python src/train_roberta.py` fine-tunes RoBERTa and writes the selected checkpoint and metrics.

Raw data, processed tables, and model artifacts are excluded from version control by `.gitignore`; the data accessions and aggregate results are described in `README.md` and `RESULTS.md`.
