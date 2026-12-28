# Using FloodLens

FloodLens maps visible surface water. To assess new inundation, compare the prediction with a pre-event reference. Review uncertain areas against the imagery before using the results.

**Model weights.** [FloodLens v1.0.0](https://huggingface.co/cearthintelligence/FloodLens) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for both weight files. The standalone commands do not require a running fAIr service.

Run the commands from the directory that contains `models/floodlens/`. For the fAIr checks, use a full checkout of the fAIr-models repository. The local Python commands also work from a standalone folder with the same model layout.

| Goal | Entry point | Input |
|---|---|---|
| Map visible water | [infer.py](../infer.py) | ONNX weights and RGB GeoTIFF chips |
| Adapt the model using raster masks | [finetune.py](../finetune.py) | PyTorch weights and paired image and mask paths in CSV files |
| Prepare the Melissa example for fAIr | [pipeline.py](../pipeline.py) in a configured fAIr checkout | [Example metadata](../finetune-example.json), XYZ imagery and [vector labels](../melissa-labels.geojson) |
| Inspect the local Melissa experiment | [Results and figures](melissa/README.md) | Recorded split, metrics and comparisons |

See the [local integration record](LOCAL_INTEGRATION.md) for the tested configuration, results and limitations.

## 1. Prepare a local Python environment

Use an isolated Python environment. On Linux or WSL, create and activate one with `python3 -m venv .venv-floodlens` followed by `source .venv-floodlens/bin/activate`. In Windows PowerShell, use `python -m venv .venv-floodlens` followed by `.\.venv-floodlens\Scripts\Activate.ps1`.

Install the [local dependencies](../requirements-local.txt) and check that the command-line modules load.

```bash
python -m pip install -r models/floodlens/requirements-local.txt
python -m models.floodlens.infer --help
python -m models.floodlens.finetune --help
```

The dependency list is unpinned. See the [export report](export_report.json) for the versions used to produce the release files. These local dependencies cover the standalone commands. The fAIr workflow uses its own container environment.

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

## 3. Fine-tune locally with raster masks

Prepare paired images and masks with matching dimensions, pixel alignment, transform and CRS. Use the same image format as for inference. Each mask must contain at least one labelled pixel. Supply a single-band 256 × 256 raster. The loader reads the first band and checks array shapes and label codes. Verify the spatial alignment yourself. Set invalid and uncertain pixels to 0 in the training mask.

| Mask value on disk | Meaning | Internal training target |
|---:|---|---:|
| 0 | Unlabelled | 255, ignored |
| 1 | Water | 1 |
| 2 | Non-water | 0 |

**Do not feed prediction masks directly into this command.** The original raster labels and the prediction masks use different codes for non-water and ignored pixels. Use human-reviewed reference masks and leave uncertain pixels unlabelled.

Create `local_area/train.csv`, `local_area/validation.csv` and, if available, `local_area/test.csv`. Paths inside each CSV are relative to `--root`. Example rows for the training file follow.

```csv
image,label
chips/train_001.tif,labels/train_001.tif
chips/train_002.tif,labels/train_002.tif
```

Use different, spatially separated areas for each file. The script rejects empty manifests and repeated image paths. It does not detect overlapping footprints, renamed duplicates or annotation polygons shared between splits. Check those separately. Include labelled water and non-water in validation and testing, especially chips with both classes. The script stops if validation water IoU is undefined. Keep the Spain and Cyclone Emnati benchmark areas out of adaptation runs.

For a comparison, reserve the test set until you have selected a strategy using validation. Start with the encoder frozen. The decoder and segmentation head remain trainable. Choose a new output directory for each run. The script creates it after training and fails if it already exists.

```bash
python -m models.floodlens.finetune --root local_area --train local_area/train.csv --validation local_area/validation.csv --weights weights/floodlens.pth --out local_area/frozen --backbone frozen
```

To compare full fine-tuning, start again from the same original weights and use the same splits.

```bash
python -m models.floodlens.finetune --root local_area --train local_area/train.csv --validation local_area/validation.csv --weights weights/floodlens.pth --out local_area/full --backbone full
```

For a final run with an independent test set, repeat the chosen command with `--test local_area/test.csv` and a fresh `--out` path such as `local_area/final`. This starts training again from the original checkpoint and evaluates the selected checkpoint and baseline after training. Omit `--test` if there is no independent test set.

Both commands default to 10 epochs, batch size 8, learning rate 0.0001 and seed 42. Override them with `--epochs`, `--batch-size`, `--lr` and `--seed`. Full fine-tuning uses one tenth of the specified learning rate for the encoder. Training uses CUDA when available and otherwise runs on the CPU.

Each run writes two files.

- `fine_tuned.pth` contains the checkpoint with the highest validation water intersection over union (IoU), including the original model at epoch zero. A `best_epoch` of 0 means the original weights were retained.
- `metrics.json` contains `best_epoch`, `baseline_validation`, `best_validation` and `history`. With a test manifest it also contains `baseline_test` and `fine_tuned_test`, evaluated after checkpoint selection. Scores are fractions. Multiply an IoU difference by 100 to express it in percentage points.

This command writes a PyTorch state dictionary. The ONNX inference command requires a separately exported ONNX model.

## 4. Use the fAIr examples

The [Ian sample](../sample/stac-item.json) exercises the sample pipeline. The model STAC item links to the [Melissa example](../finetune-example.json) for adaptation. See section 5 for the prerequisites for each workflow.

Melissa contains 64 zoom-19 RGB PNGs stored as `melissa/19/{x}/{y}.png`. The tile coordinates determine the geographic extent. Renaming PNG files to TIFF does not georeference them. In the local experiment, a wrapper reconstructed EPSG:3857 bounds from XYZ coordinates and wrote GeoTIFFs without further resampling. The adapter expects georeferenced `.tif` chips whose filenames end in `-x-y-z.tif`, such as `image-148801-235342-19.tif`.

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
