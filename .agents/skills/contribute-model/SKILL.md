---
name: contribute-model
description: Adds a base model to fAIr-models or changes one under models/, so it passes CI and review. Use when creating a model directory, porting a model to fAIr, or changing a model's pipeline, prediction code, STAC item, Dockerfile, sample or README.
---

# Contributing a model to fAIr-models

[Contributing a model](../../../docs/contributing/model.md) is the specification. This skill is the
order of work; the guide has the detail for each step.

## 1. Check scope, licences and the published score

1. Check the model fits fAIr's scope: a supported task, feature category and geometry type
   (guide: Model Scope).
2. Check the licence of the code, of each set of weights and of the training data. Local models
   inherit the base model's licence (guide: License).
3. Find where the published score comes from: which split, and whether that split shares places
   or events with training. The README states it.

## 2. Copy the closest reference model

| Task                          | Reference                                   |
| ----------------------------- | ------------------------------------------- |
| Building outlines (instances) | `models/lundai_convnext_buildings/`         |
| Building damage, pre and post | `models/dinov3_damage/`                     |
| Road centerlines              | `models/chesapeake_rsc_v2/`                 |
| Grid classification           | `models/yolo_swag_waste_grid_segmentation/` |

Keep its file names, step names and test names, and replace the model code.

## 3. Write the code

1. `predict.py` holds `predict(session, input_images, params)`, `preprocess` and `postprocess`,
   and imports nothing from ZenML, mlflow, `fair.zenml` or `fair.client`, in itself or in the
   model modules it imports. Helpers that training also uses go in their own module, such as
   `grid.py`.
2. `pipeline.py` holds `training_pipeline`, `inference_pipeline` and the `split_dataset`,
   `train_model`, `evaluate_model` and `export_onnx` steps, and imports the three functions from
   `predict.py`. A prediction-only model needs only `inference_pipeline`.
3. `split_dataset` returns `split_info` naming the chips or areas of each split. Training reads
   the train split only; evaluation reads the val split only.
4. `evaluate_model` logs every metric in `fair:metrics_spec`, and logs the base model's scores
   on the same val split with `log_baseline_metrics`.
5. To tune inference parameters after training, follow the guide's Tuned inference parameters
   section. Promotion makes them the local model's defaults.
6. Use maintained libraries and `fair/` helpers before writing tiling, mosaics, reprojection,
   metrics, splits, early stopping or ONNX export yourself.

## 4. Write `stac-item.json`

1. Start from the reference model's item; follow MLM v1.5.1, then the `fair:` fields the guide
   lists.
2. `mlm:hyperparameters` and `fair:hyperparameters_spec` follow the guide's Hyperparameters
   section: the required keys, a spec entry for each, at most 10 entries.
3. `fair:preview` gives the centre, imagery and zoom (`recommended`, `min`, `max`) of a place
   where the model performs well.
4. Build `sample/` with `fair dataset build --from-preview`.

## 5. Write the Dockerfile and README

1. Use the five stages in the guide's Dockerfile section. `inference` is distroless and copies
   `predict.py` and the modules it imports.
2. Set `ARG FAIR_PY_OPS_VERSION=<version>` above the first `FROM`, and repeat the bare
   `ARG FAIR_PY_OPS_VERSION` in each stage that installs fair-py-ops, as the reference models do.
3. `Dockerfile.dockerignore` keeps `sample/`, artifacts and caches out of the build context.
4. The README says what the model detects, where it was trained and tested, its scores with
   their split, its limits and its licence, in prose.

## 6. Check it

Run each, and fix the cause of any failure:

```bash
just lint && just test && just validate
docker build -f models/<model>/Dockerfile --target test -t <model>:test .
docker run --rm --entrypoint "" -e FAIR_FORCE_CPU=1 -v "$PWD:/workspace" -w /workspace \
  <model>:test python -m pytest -o addopts='' models/<model>/tests --model-dir=models/<model>
just setup
just example <model>
just test-serve <model>
just try <model> --labels <labels.geojson> --imagery '<TMS URL>' --zoom <zoom>
```

For a trainable model, use labels from an area the base model didn't train on, saved to a local
file. The fine-tuned model must beat the base
model on held-out labels. Look at both models' predictions on imagery before quoting a score.

## 7. Open the pull request

Fill in the pull request template, complete the PR Checklist in the guide, then run the
`review-model` skill.
