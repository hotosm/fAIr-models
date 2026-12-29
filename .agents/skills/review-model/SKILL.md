---
name: review-model
description: Reviews a fAIr-models model pull request, from the code to the predictions a mapper sees. Use before opening a pull request that adds or changes a model under models/, or when asked to review one.
---

# Reviewing a fAIr model

A review checks that a mapper can use the model in a real project and that every claim in the
pull request holds, against a source or a rerun.

[Contributing a model](../../../docs/contributing/model.md) sets the rules. Run the steps in
order. If `just try` in step 4 fails, report that and skip steps 6 and 8.

Write each finding with the file and line, what is wrong, the evidence, and the fix.

## 1. Code

1. Read the whole diff. Flag what the task doesn't need: unused paths, speculative options,
   wrappers that only rename, copies of `fair/` helpers, checks for impossible states, test-only
   branches, dead code and debug prints. Flag deleted or loosened tests.
2. Flag code written from scratch that a maintained library or `fair/` already provides (tiling,
   mosaics, reprojection, metrics, splits, early stopping, ONNX export), and name the function to
   use.
3. Every CI check passes. Note the predict time, parameters and FLOPs from the
   `build-model-images.yml` job summary.
4. Go through the PR checklist in the guide; each unmet item is a finding.

## 2. Pretraining, test score and licenses

1. Name the pretraining data of every part (encoder, decoder, heads), and check
   `mlm:pretrained_source` says it.
2. Find the test score's source: which split, and whether it shares places or events with
   training. The README and item description say where the model was tested.
3. Reproduce the test score from the published weights, or ask for the data and command that
   produce it.
4. Check each license (code, weights, training data) against its source. The item's `license`
   must match.

## 3. Splits

1. Train, val and any test split are spatially separate and don't share a chip or polygon.
2. `split_info` names the chips or areas, so promotion can publish the `splits` asset.
3. Look at the split map over the area and check that train and val areas don't cover the same
   objects.

## 4. Run it

1. Run `just down`, then `just try <model>`, or `just try <PR number>` after reading the diff (its code gets the
   Docker socket).
2. Look at the base model's predictions at the `fair:preview` location. Would a mapper trust
   them at first sight: clean shapes, sensible classes, nothing over clouds or empty land?
3. Skip the first try-now prediction, which includes the cold start. Then time one at the preview's
   minimum zoom, on an area not predicted before, and report it. It must return within 60 seconds.
   CI times `predict` on the tiles at the `fair:preview` center, at the same zoom.

## 5. Image size

1. Compare the `runtime` and `inference` image sizes with the other models'.
2. The `inference` stage is distroless and holds `predict.py` and its modules, without ZenML or
   training dependencies.

## 6. Fine-tune in a real area

1. Use the area the pull request gives: labels, a TMS URL per input and a zoom, away from the
   base model's training data. Ask for them if they are missing.
2. Download the labels to a file, then run
   `just try <PR number> --labels <labels.geojson> --imagery '<TMS URL>' --zoom <zoom>`. Add
   `--class-property` when the class is in another property.
3. The fine-tuned model must beat the base model on held-out labels (`fair:metrics` against
   `fair:baseline_metrics`) and by eye on the same tiles. If it doesn't, suspect the fine-tuning
   first.
4. The fine-tune works on the default hyperparameters, and the loss curves converge without
   overfitting.

## 7. Metric

1. The metric fits the task. A model whose objects are counted reports object-level scores as well
   as pixel scores.
2. `fair:metrics_spec` describes each metric so a mapper can read it.

## 8. Output and model card

1. Run an offline prediction over the area ("Map an area" in `/try-fair`) and check it matches
   try-now.
2. Every output attribute matches the item's `mlm:output` and the README.
3. Read both STAC items on `http://localhost:8082` and open View details for both models: the
   description, scores against the base model, split map, loss chart and license tell a mapper
   what the model does, where it works and how good it is.

## Report

List the findings by step, blocking first, each with its evidence: command output, scores or
screenshots. Say which steps were skipped and why.
