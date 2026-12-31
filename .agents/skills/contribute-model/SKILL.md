---
name: contribute-model
description: Adds a base model to fAIr-models or changes one under models/, so it passes CI and review. Use when creating a model directory, porting a model to fAIr, or changing a model's pipeline, prediction code, STAC item, Dockerfile, sample or README.
---

# Contributing a model to fAIr-models

[Contributing a model](../../../docs/contributing/model.md) (the guide) is the specification, and
[Model STAC item](../../../docs/contributing/model-item.md) its reference for `stac-item.json`. This
skill is the order of work; follow the guide section named in each step.

## 1. Set up and check scope

1. Run `just setup`.
2. Check the model fits the guide's "Model scope".
3. Check the license of the code, of each set of weights and of the training data (Model STAC
   item: "License"). Find where the published score comes from: which split, and whether it
   shares places or events with training.

## 2. Copy the closest reference model

Pick it from the guide's "Reference implementations". Keep its file, step and test names, and
replace the model code.

## 3. Write the code

1. `pipeline.py` and `predict.py`: the guide's "pipeline.py and predict.py", including the import
   rule in "Required exports".
2. Splits, evaluation and baseline scores: "split_dataset", "evaluate_model" and "Split so test
   sits apart from training". Split spatially, with a gap around test. `fair.stac.splits.spatial_split`
   does this and is a good start; a split of your own works if it keeps the same separation.
   `block_intervals` and `log_metric_intervals` log each test metric's interval.
3. Defaults and training: "Designing for fine-tuning".
4. Use maintained libraries and `fair/` helpers before writing tiling, mosaics, reprojection,
   metrics, splits, early stopping or ONNX export yourself.

## 4. Publish the weights

The guide's "Weights".

## 5. Write the Dockerfile, `stac-item.json`, README and sample

1. The guide's "Dockerfile".
2. `stac-item.json`: start from the reference model's item and follow Model STAC item.
3. The guide's "README.md".
4. The guide's "Sample dataset".

## 6. Check it

Fix the cause of any failure:

```bash
just lint && just test && just validate
docker build -f models/<model>/Dockerfile --target test -t <model>:test .
docker run --rm --entrypoint "" -e FAIR_FORCE_CPU=1 -v "$PWD:/workspace" -w /workspace \
  <model>:test python -m pytest -o addopts='' models/<model>/tests --model-dir=models/<model>
just build <model>
just example <model>
just test-serve <model>
just down
just try <model>
```

`just example`, `just test-serve` and `just try` are for a trainable model; see the guide's
"Trying a model in fAIr". `just try <model>` fine-tunes on the item's fine-tune example, and the
fine-tuned model must beat the base model there (View details). Look at both models' predictions
on imagery before quoting a score.

## 7. Open the pull request

Complete the guide's "PR checklist", fill in the pull request template, then run the
`review-model` skill.
