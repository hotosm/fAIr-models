# Using FloodLens

FloodLens maps visible surface water. To assess new inundation, compare the prediction with a pre-event reference. Review uncertain areas against the imagery before using the results.

**Model weights.** [FloodLens v1.0.0](https://huggingface.co/cearthintelligence/FloodLens) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for both weight files. The standalone commands do not require a running fAIr service.

Run the commands from the directory that contains `models/floodlens/`. For the fAIr checks, use a full checkout of the fAIr-models repository. The local Python commands also work from a standalone folder with the same model layout.

| Goal | Entry point | Input |
|---|---|---|
| Map visible water | [infer.py](../infer.py) | ONNX weights and RGB GeoTIFF chips |
| Adapt the model locally | [finetune.py](../finetune.py) | PyTorch weights, RGB GeoTIFFs, reviewed GeoJSON labels and optional split regions |
| Prepare the Melissa example for fAIr | [pipeline.py](../pipeline.py) in a configured fAIr checkout | [Example metadata](../finetune-example.json), XYZ imagery and [vector labels](../melissa-labels.geojson) |
| Inspect the local Melissa experiment | [Results and figures](melissa/README.md) | Recorded split, metrics and comparisons |

See the [local integration record](LOCAL_INTEGRATION.md) for the tested configuration, results and limitations.

## 1. Prepare a local Python environment

Use an isolated Python environment. On Linux or WSL, create and activate one with `python3 -m venv .venv-floodlens` followed by `source .venv-floodlens/bin/activate`. In Windows PowerShell, use `python -m venv .venv-floodlens` followed by `.\.venv-floodlens\Scripts\Activate.ps1`.

Use Python 3.13. Install the packages for both local commands below. For inference alone, use the shorter installation command in the [README](../README.md#running-floodlens).

```bash
python -m pip install numpy==2.5.5 rasterio==1.4.3 onnxruntime==1.28.0 torch==2.16.0 torchvision==0.29.2 segmentation-models-pytorch==0.6.0 onnx==1.24.0 geopandas==1.2.1 pyarrow==26.0.1
python -m models.floodlens.infer --help
python -m models.floodlens.finetune --help
```

These direct package versions match the [Dockerfile](../Dockerfile). See the [export report](export_report.json) for the versions used to produce the release files. These local dependencies cover the standalone commands. The fAIr workflow uses its own container environment.

Download the files for your workflow — [ONNX for inference](https://huggingface.co/cearthintelligence/FloodLens/resolve/8aa0a637cb85ec12c6ed58a48d10014e7af5591b/floodlens.onnx) and [PyTorch for fine-tuning](https://huggingface.co/cearthintelligence/FloodLens/resolve/8aa0a637cb85ec12c6ed58a48d10014e7af5591b/floodlens.pth). These links point to the revision in [the model STAC item](../stac-item.json).

Place the `M1_S2` weights you need in a separate `weights/` directory at the repository root. Use `floodlens.onnx` for inference and `floodlens.pth` for fine-tuning. Compare each SHA-256 digest with the corresponding entry in the export report before use. For example, on Windows run the following in PowerShell for the files you have.

```powershell
Get-FileHash -Algorithm SHA256 -Path .\weights\floodlens.onnx
Get-FileHash -Algorithm SHA256 -Path .\weights\floodlens.pth
```

On Linux or WSL, use `sha256sum weights/floodlens.onnx` or `sha256sum weights/floodlens.pth`. Stop if the digest differs.

Keep the original weights and local run outputs outside the model directory.

## 2. Run local inference

Put georeferenced, 256 × 256 pixel, three-band uint8 RGB GeoTIFF chips directly in `local_area/chips/`. Each needs a valid CRS and transform. The command reads `*.tif` in that folder only. It expects raw RGB values from 0 to 255 and performs normalisation internally. Prepare larger rasters as individual chips first. For the packed Ian sample, follow the unpacking steps below.

```bash
python -m models.floodlens.infer --model weights/floodlens.onnx --images local_area/chips --out predictions
```

The wrapper uses ONNX Runtime on the CPU. Choose a fresh output folder to avoid overwriting files from a previous run.

| Output | How to read it |
|---|---|
| `predictions/masks/<input stem>.tif` | One aligned single-band mask per chip. Values are 0 for non-water, 1 for water and 255 for invalid input pixels. |
| `predictions/water.geojson` | A WGS84 feature collection. Each water polygon has numeric `class` 1 and a `confidence` equal to the mean water softmax score within the polygon. |

Check that each mask aligns with its source chip. Inspect shorelines, shadows and vegetation against the RGB imagery. The confidence score is uncalibrated. Polygons end at chip edges, so merge adjoining features if needed. Merging cannot recover a missed section of a waterway.

### Run the bundled Hurricane Ian sample

The [sample](../sample/stac-item.json) stores 25 chips in one packed GeoTIFF. The standalone CLI expects individual chips. In a full fAIr-models checkout, use the repository's bundle dependencies to unpack a fresh copy. Choose an unused output directory for each run.

```bash
uv run --extra bundle python -c "from pathlib import Path; from fair.sample import unpack_sample; unpack_sample(Path('models/floodlens/sample/stac-item.json'), Path('local_area/ian'))"
```

Run inference in the standalone environment from section 1.

```bash
python -m models.floodlens.infer --model weights/floodlens.onnx --images local_area/ian/chips-image --out predictions_ian
```

Expect 25 masks in `predictions_ian/masks/` and a `predictions_ian/water.geojson` file. The unpacked labels are in `local_area/ian/labels/labels.geojson`. The [Ian comparison](ian_comparison.png) shows a gap in a narrow canal that persisted when the chip grid shifted. Ian was a training event, so use this example to check the workflow and inspect predictions.

## 3. Fine-tune locally with GeoJSON labels

Place north-up, non-overlapping, georeferenced 256 × 256 RGB uint8 GeoTIFFs in `local_area/chips/`. The chips must share a CRS. Use a GeoJSON FeatureCollection of reviewed polygons or multipolygons in WGS84 longitude and latitude. Each feature in `local_area/labels.geojson` needs a `class` property equal to `water` or `non-water`. See the [Melissa labels](../melissa-labels.geojson) for an example. The command projects the labels onto each chip and ignores unlabelled and invalid pixels. It rejects conflicting class labels at the same valid pixel.

### Check the split before training

```bash
python -m models.floodlens.finetune --images local_area/chips --labels local_area/labels.geojson --out local_area/check --prepare-only
```

By default, the command reserves roughly the easternmost fifth of chip columns for validation, or northern rows for a single column. This works best on a regular grid. It creates no test set by default. The standalone split differs from the fAIr adapter and the earlier Melissa experiments. The published scores refer to their original splits.

For explicit boundaries, add `--regions local_area/regions.geojson`. Draw non-overlapping polygons in a second GeoJSON FeatureCollection with a `split` property of `train`, `validation` and optionally `test`. Each chip must fit entirely within one split to be used. Leave a gap between regions if nearby scenery could inflate performance. Keep the Spain and Cyclone Emnati benchmark areas out of adaptation runs.

The command drops entire label features that span multiple assigned splits. It skips chips without remaining valid annotations and requires both classes across each retained split. Review `split.geojson` in QGIS for chip footprints, assigned splits and the `used` flag. Check `split_summary.json` for used chip counts, pixel counts in non-water then water order, and excluded zero-based feature indices. If a split loses a class, revise the boundaries or supply additional reviewed labels.

### Train and evaluate

Use a fresh output folder and the same region option as in the split check. This example uses automatic splitting.

```bash
python -m models.floodlens.finetune --images local_area/chips --labels local_area/labels.geojson --weights weights/floodlens.pth --out local_area/frozen --backbone frozen
```

For a three-way split, use the explicit regions file after checking its boundaries.

```bash
python -m models.floodlens.finetune --images local_area/chips --labels local_area/labels.geojson --regions local_area/regions.geojson --weights weights/floodlens.pth --out local_area/final --backbone frozen
```

Use `--backbone full` to update the encoder at one tenth of the decoder learning rate. Defaults are 10 epochs, batch size 8, learning rate 0.0001 and seed 42. Override these with `--epochs`, `--batch-size`, `--lr` and `--seed`. The seed affects training and leaves spatial assignments unchanged.

Training writes the two split files plus `fine_tuned.pth` and `metrics.json`. The checkpoint with the highest validation water IoU wins. Epoch zero retains the original weights. Only after selection does the command score the optional test area with both checkpoints. Use validation for model choice and reserve the test scores for final reporting. Scores are fractions. Export the selected PyTorch checkpoint separately for ONNX inference.

## 4. Use the fAIr examples

The [Ian sample](../sample/stac-item.json) exercises the sample pipeline. The model STAC item links to the [Melissa example](../finetune-example.json) for adaptation. See section 5 for the prerequisites for each workflow.

Melissa contains 64 zoom-19 RGB PNGs hosted on [Hugging Face](https://huggingface.co/datasets/cearthintelligence/FloodLens-Examples/tree/60725ef988439a69a6a2f29d219995ec17142a96/melissa/19) at `melissa/19/{x}/{y}.png`. The tile coordinates determine the geographic extent. Renaming PNG files to TIFF does not georeference them. In the local experiment, a wrapper reconstructed EPSG:3857 bounds from XYZ coordinates and wrote GeoTIFFs without further resampling. The adapter expects georeferenced `.tif` chips whose filenames end in `-x-y-z.tif`, such as `image-148801-235342-19.tif`.

Supply a single GeoJSON or GeoParquet label file with a defined CRS. If passing a directory, place exactly one `.geojson` or `.parquet` file in it. The adapter rasterises explicit water and non-water polygons. Numeric `label` values take precedence when present (1 water, 0 non-water). Otherwise the `class` strings are `water` and `non-water`. Unlabelled areas are ignored. Resolve overlaps between different classes before running. **Vector `label=0` means non-water. Raster training code 0 means unlabelled.**

### Interpreting Melissa results

The default adapter groups tiles into 4 × 4 XYZ blocks and uses seed 42 with a nominal validation fraction of 0.2. For the complete 64-tile grid, this gives 50 training and 14 validation tiles before label filtering. Check the actual split for each run. Tiles without valid labelled pixels are excluded from the loader. Without a separate test split, the adapter evaluates on the same validation tiles used to select the checkpoint.

The [recorded local experiment](melissa/README.md) used a separate wrapper, removed four polygons crossing split boundaries and retained 37 training, five validation and ten local test tiles. This split produced a small validation gain and unchanged held-out scores. The default fAIr run uses a different split. Report its results separately. Melissa contributed to base checkpoint selection, so both exercises concern adaptation within a familiar event.

## 5. Check fAIr integration

### Prepare the checkout

Use a Linux environment with Docker, Git, uv and just. Follow the [upstream contribution guide](https://hotosm.github.io/fAIr-models/contributing/model/) for your revision. Confirm that the following are available before running the release checks.

- A full checkout including `models/floodlens/stac-item.json` and the separate Ian sample item.
- Model assets accessible to the validator and runtime. The original demo served local copies. The release item uses public Hugging Face URLs.
- A reachable XYZ template for the Melissa example. The tested dataset API rejected a private tile host. The local integration run used public GitHub tiles for the dataset build and verified the 64 PNGs against the staged copies.
- A clean Docker environment or a separate Docker context for the chosen workflow. Check existing projects with `docker compose ls -a`.

### Check the sample and serving workflows

These are the repository recipes for a configured checkout. The recorded local test used additional setup described in [LOCAL_INTEGRATION.md](LOCAL_INTEGRATION.md). It does not establish that the unmodified release recipes pass.

Run each command from the repository root and check its result before continuing.

```bash
just setup
just validate
just build floodlens
just example floodlens
just test-serve floodlens
```

`just setup` installs dependencies and Git hooks, starts services and registers the ZenML stack. `just validate` checks STAC items and model pipelines across the repository. The example uses the Ian sample. The serving test uses the latest locally registered trained ONNX model and a separate OpenAerialMap area in Nepal. It does not reproduce the Melissa comparison.

Use `just down` to stop the development services while retaining their state. Avoid `just tear` if you need to keep volumes or training artefacts.

### Try the Melissa workflow separately

The development stack and Try fAIr can share ports, service names and the Compose project name `fair`. Stopping containers alone does not isolate the two projects. Use an isolated Docker environment for this workflow if you need to preserve an existing stack. Review the checkout before running it because the worker has Docker access.

```bash
just try --help
just try floodlens --category other --overrides '{"epochs":1,"batch_size":2}'
```

The command above requests the linked Melissa example in a compatible checkout. Check that the example's imagery URLs resolve from the worker. The optional `--sample` flag selects Ian instead. Keep temporary demo URLs and private credentials out of release metadata.

In Try fAIr, switch to **Advanced** and check both **Base Models** and **Local Models**. Model visibility depends on the signed-in user's access. In the tested frontend, the pinned base model appeared in API results under `other`, but the picker omitted that category. The fine-tuned model was private. Interactive prediction remains unverified.

### Interpret the recorded service test

The local backend completed registration, dataset creation, one epoch of fine-tuning with batch size 2 and local publication. Direct requests to `POST /predict` returned HTTP 200 for both models at a confidence threshold of 0.50. The [Melissa comparison](melissa_comparison.png) shows 44 base-model features and 38 fine-tuned features on the same grid. These counts confirm that both responses contained polygons. They do not measure accuracy.

The local run required a Docker logging adjustment for ZenML steps and a cached PROJJSON v0.7 schema for publication. See the [integration record](LOCAL_INTEGRATION.md) for details. Keep the [separate adaptation experiment](melissa/README.md) and the [independent benchmark](../README.md#independent-test) distinct when reporting results.
