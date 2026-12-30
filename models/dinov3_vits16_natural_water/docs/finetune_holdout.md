# Additional held-out fine-tuning evaluation (3 seeds)

Independent check of whether fine-tuning the published base model helps on areas it never trained on.
For each seed, whole 4×4 tile blocks (~20% of the chips) were held out **before** fine-tuning; the pipeline
split the rest into train/val and selected the best epoch on val, then both models were scored on the
held-out chips. Scores below are averages over seeds 42, 43 and 45 (seed 44 was skipped because its
Petrovskoe validation tiles had no water).

| Area | Labelled tiles | Water IoU, base | Water IoU, fine-tuned | Seeds improved |
|---|---:|---:|---:|---:|
| Freetown, Sierra Leone (Kolleh Town + Kroo Bay + CBD; muddy water) | 27 | 0.174 | **0.783** | 3 / 3 |
| Petrovskoe (96 labelled tiles; previous example) | 96 | 0.876 | 0.877 | 1 / 3 |

- **Freetown:** base model recall was 18% (precision 0.96); after fine-tuning recall rose to 88%
  (precision 0.89). Fine-tuning strongly helps where the base model misses turbid water.
- **Petrovskoe:** base model is already strong here (0.876), so fine-tuning gives no meaningful gain.
- **Limits:** small test (5–8 Freetown tiles and 19–20 Petrovskoe tiles scored per split); only 96 of the
  ~380 tiles in the Petrovskoe rectangle are labelled; the Freetown fine-tuned models are experimental and
  not published.

The PR's reproducible fine-tune example is the single-layer **Kolleh Town** example (`finetune-example.json`,
15 chips / 48 polygons), a subset of the Freetown experiment.
