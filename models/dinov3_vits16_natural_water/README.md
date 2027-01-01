# DINOv3 ViT-S/16 natural water bodies

## Overview

Outlines natural water bodies, such as lakes, ponds, rivers, streams and reservoirs, in
RGB aerial and satellite imagery with a ground resolution under 1 m. It returns one
polygon per water body in EPSG:4326, with a `confidence` value (the mean water probability
inside the polygon). Water that runs across neighbouring chips is merged into one polygon.

Built by Rasha Salim and Shashi Gharti for HOT's fAIr and its open call for Earth-observation
GeoAI models (WASH category). It supports fine-tuning in fAIr.

- **Task:** semantic segmentation (water vs. background), output as polygons
- **Input:** RGB chips, 256×256 px, under 1 m ground resolution (trained on zoom 19 tiles, mostly ~0.17 m)
- **OSM features:** `natural=water`, including `water=lake|pond|river|reservoir|oxbow|stream_pool|lagoon`

## Files

| Path | What |
|---|---|
| `pipeline.py` | ZenML training/inference pipelines (`split_dataset`, `train_model`, `evaluate_model`, `export_onnx`) and re-exported `preprocess` / `postprocess` / `predict` |
| `predict.py` | Serving: `preprocess`, `postprocess`, `predict` (polygons merged across chips) |
| `net.py` | Model: DINOv3 ViT-S/16 + fixed multi-scale neck + UperNet (mask, boundary, distance heads + aux) |
| `data.py`, `augment.py`, `targets.py`, `train.py` | Data loading, augmentation, losses/targets/metrics, training loop |
| `stac-item.json` | STAC-MLM metadata, final metrics, split spec, hyperparameters, HF asset links |
| `sample/` | Packed sample dataset (36 chips at Petrovskoe, held-out test area) |
| `splits.geojson` | Train / validation / test areas for the final dataset |
| `finetune-example.json`, `finetune-labels.geojson` | Fine-tune example: 15 chips / 48 water polygons at Kolleh Town (Sierra Leone, held-out test area) with mask-derived water polygons |
| `notebooks/` | Colab notebooks from `geoai-wbi/notebooks/`: `dinov3_upernet.ipynb` (base training), `test_pipeline_colab.ipynb` (fAIr pipelines), `water_test_serve.ipynb` (test-serve check) |
| `scripts/` | Helpers to build sample, splits/fine-tune example, checkpoint, and score the base model |

## Architecture

- **Encoder:** DINOv3 ViT-S/16 (LVD-1689M); features after blocks 3, 6, 9, 12 (1-based)
  with final LayerNorm; blocks 1–8 frozen, blocks 9–12 fine-tuned at 0.1× the decoder
  learning rate; encoder kept in eval mode.
- **Neck:** fixed weightless pyramid (scales 4, 2, 1, 0.5 → 64/32/16/8 px maps).
- **Decoder:** UperNet with 128 channels; pyramid pooling bins 1/2/3/6 on the coarsest map,
  top-down FPN, all levels fused at 64×64 and upsampled ×2 to 256×256.
- **Heads:** water mask, shoreline boundary band (2 px), signed distance (clipped at 15 px),
  plus an auxiliary head on the third feature tap. Only the water mask is used at inference;
  the other heads sharpen shorelines during training.
- **Export:** a single ONNX graph (opset 18) maps `image`, a normalised float32 array of shape
  `(batch, 3, 256, 256)`, to `water_prob`, a float32 array of shape `(batch, 1, 256, 256)`.

## Training data

`dataset_clean_final` — **1,869 RGB 256×256 chips** with binary water masks (0 = no water,
255 = water):

| Source | Train | Val | Test | Total | Labels |
|---|---:|---:|---:|---:|---|
| Main (OpenAerialMap) | 1,032 | 264 | 170 | 1,466 | OSM 921 + hand labels 545 |
| RivAIrSet (Basento River, Italy) | 304 | 0 | 0 | 304 | `rivairset_sam_expert` |
| OAM Asia | 36 | 36 | 27 | 99 | model-assisted + Label Studio |
| **Total** | **1,372** | **300** | **197** | **1,869** | |

Split (`split_final.json`): whole locations, 25 km rule (30 groups; shortest distances
train↔val 35 km, train↔test 52 km, val↔test 69 km). RivAIrSet is in train; OAM Asia is
36/36/27; test = 170 main + 27 Asia. All imagery is recorded as CC-BY-4.0; labels are
OSM ODbL + hand labels + model-assisted masks (review before treating as ground truth).

## Training recipe (run R5_final, seed 42)

- Optimiser/schedule: AdamW (weight decay 0.01), OneCycle (2% warmup), lr 1e-3 decoder,
  encoder blocks 1e-4, gradient clipping 1.0.
- 40 epochs, batch 8, early stopping patience 15; best epoch by validation IoU; threshold
  picked on validation (grid 0.30–0.70 → **0.50**).
- EMA decay 0.998 with 200-step warmup, buffers averaged.
- Loss (nodata ignored): edge-weighted mask BCE (label smoothing 0.05, weight
  `1 + 4·exp(-d²/18)` where `d` is distance to shoreline) + batch Dice + boundary BCE
  (`pos_weight=8`, weight 0.268) + Huber signed distance (weight 0.472) + auxiliary head
  (weight 0.218).
- Augmentation: base geometric only — horizontal/vertical flips, 90° rotations,
  scale-crop and zoom-out, plus lake_pond / meandering / roof / bare_soil; no photometric
  augmentation.

## Accuracy

Final evaluation: **R5_final seed 42 re-scored on the corrected test set (2026-12-29; not
retrained)**. Default inference settings: `confidence_threshold=0.50`, `min_area_px=32`.

| Metric | Test (197 chips) |
|---|---:|
| Water IoU | **0.8337** |
| Water Precision | **0.9799** |
| Water Recall | **0.8482** |
| Water F1 | **0.9093** |
| Boundary IoU (3 px band) | **0.1887** |
| Polygon Precision @ IoU>0.5 | **0.6571** |
| Polygon Recall @ IoU>0.5 | **0.4012** |
| Polygon F1 @ IoU>0.5 | **0.4982** |

- Test loss 0.5468; best epoch 34/40; validation loss 0.4313; validation IoU **0.9138**
  (main 0.9292, OAM Asia 0.7917 at threshold 0.50); training time 9.9 min, peak GPU 1.67 GB.
- Test breakdown: main (170 chips) IoU 0.8190; OAM Asia (27 chips) IoU 0.8777.
- Weakest water types: `light_blue 0.000`, `none 0.014`.
- An earlier pre-correction test run (2026-12-28) reported IoU 0.8765 on the uncorrected
  test set; superseded by the retest above.

## Additional held-out fine-tuning evaluation (3 seeds)

Independent check on areas the base model never trained on (whole 4×4 tile blocks held out before
fine-tuning; 3 seeds: 42, 43, 45):

| Area | Labelled tiles | Water IoU, base | Water IoU, fine-tuned | Seeds improved |
|---|---:|---:|---:|---:|
| Freetown, Sierra Leone (Kolleh Town + Kroo Bay + CBD; muddy water) | 27 | 0.174 | **0.783** | 3 / 3 |
| Petrovskoe (96 labelled tiles) | 96 | 0.876 | 0.877 | 1 / 3 |

Freetown recall rose from 18% to 88% (precision 0.96 → 0.89). Petrovskoe is already strong for the
base model, so fine-tuning gives no meaningful gain there. Details and limits:
`docs/finetune_holdout.md`.

## Limitations

- Muddy, grey and light-blue water is often missed (turbid brown / grey water IoU ~0.33
  in earlier tests); light-blue water is especially weak.
- Coastal/turbid bays have low recall; open sea along a coast can be detected as water.
- Does not distinguish natural from artificial water; swimming pools, fountains and flooded
  fields may be detected.
- Shorelines can be off by a few pixels (boundary IoU is low); polygons are better for
  locating and counting water bodies than for precise outlines.
- Trained only on RGB imagery under 1 m; not for coarser imagery, multispectral bands, SAR
  or night imagery.
- OAM Asia and some RivAIrSet labels are model-assisted / SAM-derived; review predictions.
- Fine-tuning split uses spatial blocks; weaker separation than the base model's geographic
  group split.

## Usage

- **Inference parameters:** `confidence_threshold` (default 0.50; lower to catch more turbid
  water, raise to cut false positives) and `min_area_px` (default 32).
- **Fine-tuning in fAIr:** defaults work on roughly 100–200 labelled chips; the fine-tuned
  model beats the base on held-out labels (see `SUBMISSION_CHECKLIST.md` in `geoai-wbi` for
  the current evidence).
- **Local checks:** `just validate`, `just test`, `just build dinov3_vits16_natural_water`,
  `just example dinov3_vits16_natural_water --epochs 2`, `just test-serve dinov3_vits16_natural_water`.

## Weights

Published on Hugging Face (pinned commit `ddeb171`):

- `https://huggingface.co/rashasalim22/dinov3s_water/resolve/ddeb1710ca49cc6ef5d873805fb208246df8ceea/dinov3_vits16_natural_water.onnx`
- `https://huggingface.co/rashasalim22/dinov3s_water/resolve/ddeb1710ca49cc6ef5d873805fb208246df8ceea/dinov3_vits16_natural_water.pt`

Training dataset: `https://huggingface.co/datasets/rashasalim22/dinov3s_water_oam`.

## Citation

If you use this model, please cite DINOv3 and this model card.

```bibtex
@misc{simeoni2025dinov3,
  title         = {DINOv3},
  author        = {Sim{\'e}oni, Oriane and others},
  year          = {2025},
  eprint        = {2508.10104},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2508.10104}
}

@misc{salim2026naturalwater,
  title        = {DINOv3 ViT-S/16 natural water bodies, a fAIr model},
  author       = {Salim, Rasha and Gharti, Shashi},
  year         = {2026},
  howpublished = {Humanitarian OpenStreetMap Team, fAIr-models repository}
}
```

## License

The code and weights use the same licence as DINOv3, the DINOv3 License
(`https://ai.meta.com/resources/models-and-libraries/dinov3-license/`). No further
restrictions are added. The training imagery is under CC-BY-4.0, and the training labels
taken from OpenStreetMap are under ODbL-1.0. In `stac-item.json` the licence is recorded as
`other`, with a link to the DINOv3 License.
