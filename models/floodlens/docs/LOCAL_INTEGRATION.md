# FloodLens local fAIr integration check

**25 December 2026 · Hurricane Melissa, Jamaica**

The local fAIr backend registered FloodLens, built the Melissa dataset, completed one epoch of fine-tuning and published the resulting model to the local STAC catalogue. The inference service returned GeoJSON for both ONNX models. Interactive prediction through Try fAIr remains unverified.

## Validation results

The local fAIr run used one epoch and a batch size of 2. The pipeline assigned whole 4 × 4 XYZ blocks to training (50 tiles) and validation (14 tiles) using seed 42. It scored both checkpoints on the same reviewed validation pixels, ignoring unlabelled areas. The table uses the published STAC item's `fair:baseline_metrics` and `fair:metrics`.

| Metric | Base | Fine-tuned | Change (percentage points) |
|---|---:|---:|---:|
| Water IoU | 98.0960% | 98.1489% | +0.0529 |
| Water F1 | 99.0389% | 99.0658% | +0.0269 |
| Water precision | 100.0000% | 99.9953% | -0.0047 |
| Water recall | 98.0960% | 98.1534% | +0.0574 |
| Non-water IoU | 99.5359% | 99.5487% | +0.0128 |
| Non-water F1 | 99.7674% | 99.7739% | +0.0064 |
| Non-water precision | 99.5359% | 99.5499% | +0.0139 |
| Non-water recall | 100.0000% | 99.9989% | -0.0011 |

Water IoU rose by 0.0529 percentage points. Water recall increased slightly and precision fell slightly. The pipeline used validation water IoU to select the checkpoint. Reconstructing the default split from the 64 published tile coordinates showed that four of the 31 polygons extend across the training and validation areas. The tiles are distinct, but parts of the same labelled features can occur on both sides. These scores describe local adaptation on the validation split. This run had no independent test split.

The [separate Melissa experiment](melissa/README.md) removed boundary-crossing polygons and used three subsets. Its scores are reported separately because the evaluation pixels differ.

## Inference results

Both requests used the same 8 × 8 grid of 256 × 256 RGB tiles at zoom 19, the same bounding box and a confidence threshold of 0.50. The client submitted the requests directly to the inference container using `POST /predict`.

| ONNX model | HTTP status | GeoJSON features |
| --- | ---: | ---: |
| Base | 200 | 44 |
| Fine-tuned on Melissa, one epoch, batch size 2 | 200 | 38 |

![Four views of the Melissa site showing RGB imagery, reviewed labels, base predictions and fine-tuned predictions](melissa_comparison.png)

Both predictions follow the main water body and the curved channel on the right. A straight step in the predicted boundary near the channel appears in both outputs and warrants inspection against the tile grid. The cause is unconfirmed.

Panel B shows 21 reviewed water polygons in blue and 10 non-water polygons in yellow. Unshaded areas in that panel are unlabelled. Panels C and D show predicted water in blue. The model maps visible water, including water that may have been present before the storm.

The comparison reuses the fine-tuning area. Feature counts can change when polygons split or merge. The difference of six features does not establish an accuracy gain or a change in water area. Use the independent evaluation for performance claims.

Imagery © Maxar Technologies, 2 November 2025. C-Earth Intelligence cropped, reprojected and tiled the imagery. See the [imagery attribution](../melissa/README.md) and [CC BY-NC 4.0 licence](https://creativecommons.org/licenses/by-nc/4.0/).

## Test conditions and local changes

The test ran on Ubuntu under WSL 2 with Docker and a local fAIr Compose deployment. It used a staged model definition and local services. The release configuration still requires separate validation.

- **Registration.** The staged STAC item used coverage derived from nine training-event footprints, a temporary licence value for private testing, and local weight URLs. The inference endpoint used a Docker network IP accepted by the registration API.
- **Imagery.** The dataset API rejected a private tile host. All 64 PNGs on the contributor fork matched the staged copies byte for byte. The dataset build used the public URLs. The two prediction requests used the matching tiles served locally.
- **Training.** The first job failed when the ZenML orchestrator received no iterable log stream. The demo worker used Docker's `json-file` driver for step containers on the successful retry.
- **Publication.** The API could not resolve the [PROJJSON v0.7 schema](https://proj.org/schemas/v0.7/projjson.schema.json). The demo API loaded a local copy into the validator cache. Validation remained enabled and rejected an invalid CRS during the check.

## Remaining checks

- **Try fAIr.** The anonymous base-model query with `category=other&is_pinned=true&expand=stac` returned FloodLens with STAC metadata. The picker displayed Buildings, Roads, Solar Panels and Trees. It offered no Other category. The fine-tuned model was private and appeared only in authenticated API results. Confirm the supported water category and test interactive prediction with the maintainers.
- **Release.** The [base weights](https://huggingface.co/cearthintelligence/FloodLens) are now public under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both files downloaded without authentication and matched the sizes and SHA-256 digests in the [export report](export_report.json). The target deployment still needs to run the release workflow using the published assets.
