---
name: review-model
description: Reviews a fAIr-models model pull request, from the code to the predictions a mapper sees. Use before opening a pull request that adds or changes a model under models/, or when asked to review one.
---

# Reviewing a fAIr model

A review checks that a mapper can use the model in a real project and that every claim in the
pull request holds, against a source or a rerun.

[Contributing a model](../../../docs/contributing/model.md) sets the rules. Run the steps in
order. If `just try` in step 4 fails, report that and skip steps 3.2, 6, 7.3 and 8.

Open the review with one line naming what passed, such as the split or the scores. Then write
each finding with the file and line, what is wrong, the evidence, and the fix.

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
5. The diff stays inside the model's folder and holds what the pipeline, item and README need.
   Previews, tiles, CSVs and evaluation reports go in the pull request or on Hugging Face.

## 2. Pretraining, test score and licenses

1. Name the pretraining data of every part (encoder, decoder, heads), and check
   `mlm:pretrained_source` says it. The item credits the authors or organisation and links the
   training code and dataset, pinned to a commit where the host allows.
2. Find the test score's source: which split, and whether it shares places or events with
   training. The README and item description say where the model was tested.
3. Optional: reproduce the test score from the published weights, or ask for the data and
   command that produce it.
4. Check each license (code, the exact weights file, training data) against its source. The
   item's `license` is the license of the weights files, or `other` with a `license` link to each
   when several apply.

## 3. Splits

1. `split_dataset` keeps test spatially apart from train and validation, with a gap around test
   ([decision record](../../../docs/decisions/0001-spatial-test-split.md)).
   `fair.stac.splits.spatial_split` makes such a split; a model's own split is fine if it keeps
   the same separation. A model that gives `split_areas` gives a `test` area too.
2. After step 4, open "Data splits" in the fine-tuned model's View details and check that the
   test area and its gap keep test objects out of train and val.

## 4. Run it

1. Run `just down`, then `just try <model>`, or `just try <PR number>` after reading the diff (its code gets the
   Docker socket).
2. Look at the base model's predictions at the `fair:preview` location. Would a mapper trust
   them at first sight: clean shapes, sensible classes, nothing over clouds or empty land?
   Objects crossing a tile edge come out whole, parts left after splitting multipolygons are
   filtered, and a model that takes footprints as input returns every footprint.
3. Skip the first try-now prediction, which includes the cold start. Then time one at the preview's
   minimum zoom, on an area not predicted before, and report it. It must return within 60 seconds.
   CI times `predict` on the tiles at the `fair:preview` center, at the same zoom.

## 5. Images

1. Optional: compare the `runtime` and `inference` image sizes with the other models'.
2. When `mlm:training` declares `mlm:accelerator: cuda`, the training image's torch is a CUDA
   build (CI checks this). The Dockerfile pins every library version.
3. The `inference` stage is distroless and holds `predict.py` and its modules, without ZenML or
   training dependencies.

## 6. Fine-tune in a real area

1. Use the area the pull request gives: labels, a TMS URL per input and a zoom, away from the
   base model's training data. Ask for any that are missing.
2. Download the labels to a file, then run
   `just try <PR number> --labels <labels.geojson> --imagery '<TMS URL>' --zoom <zoom>`. Add
   `--class-property` when the class is in another property.
3. The fine-tuned model must beat the base model on held-out labels (`fair:metrics` against
   `fair:baseline_metrics`). If it doesn't, suspect the fine-tuning first.
4. The run above uses the default hyperparameters unchanged, without `--overrides`. A
   hyperparameter search inside `train_model` is a finding
   ([Choose defaults on small areas](../../../docs/contributing/model.md#choose-defaults-on-small-areas)).
5. `log_loss_history` logs the train and validation loss of every epoch, and the loss chart in
   View details makes sense: both curves fall and level off, and validation loss doesn't climb
   while train loss keeps falling. A flat or one-point chart is a finding.
6. Compare both models' output on the new area's tiles. A mapper can use the fine-tuned output
   without further post-processing: shapes follow the objects, edges are clean, neighboring
   objects stay separate, and slivers and fragments are filtered. Take screenshots.

## 7. Metric

1. The metric fits the task. A model whose objects are counted reports object-level scores as well
   as pixel scores.
2. Each pixel or cell score beats two dummy predictions on the same test labels: one class
   everywhere, for whichever class scores highest, and classes drawn at random in the shares they
   have in the test labels. Object-level scores have no such dummy; step 6.3 is their baseline.
3. The scores don't mislead. Compare them with the predictions on the test tiles: a high score
   next to poor output, or labels dropped before scoring, is a finding.
4. `evaluate_model` logs `block_intervals` with `log_metric_intervals`. A change from the base
   model whose interval holds 0 can't be told from 0 on these test blocks; report it that way.
5. `fair:metrics_spec` describes each metric so a mapper can read it.

## 8. Output and model card

1. Optional: run an offline prediction over the area ("Request larger area" in
   `/try-fair`) and check it matches try-now.
2. Every output attribute matches the item's `mlm:output` and the README.
3. Read both STAC items on `http://localhost:8082` and open View details for both models: the
   description, scores against the base model and license tell a mapper
   what the model does, where it works and how good it is.

## Report

List the findings by step, blocking first, each with its evidence: command output, scores or
screenshots. Say which steps were skipped and why.
