# Running and verifying the model

Run commands from the repository root with Python 3.12. Install the package
requirements and the fAIr pipeline dependencies in an isolated environment:

```powershell
python -m pip install -r models/open_ground_unet_resnet34/requirements.txt
python -m pip install pytest "fair-py-ops[pipeline,serve]==0.11.0"
```

On machines with QGIS/PostgreSQL PROJ overrides, clear PROJ_DATA and PROJ_LIB in
the current terminal so the active Python environment uses its own database.

## Export

Only use --trusted-legacy with a training checkpoint you control. Export creates
a sanitized checkpoint, checked ONNX graph, checksums, parameter/FLOP counts, and
numerical parity results. Existing output paths are never overwritten.

```powershell
python -m models.open_ground_unet_resnet34.scripts.cli export --checkpoint path/to/best.pt --out runs/model_export --trusted-legacy
```

## Automated verification

```powershell
$env:OPEN_GROUND_CHECKPOINT = (Resolve-Path path/to/checkpoint.pt).Path
python -m pytest -o addopts='' models/open_ground_unet_resnet34/tests --model-dir=models/open_ground_unet_resnet34 -q
```

Tests cover checkpoint portability, ONNX parity, class/ignore handling, spatial
splits, training/evaluation entrypoints, HTTP-compatible prediction, joined
geometry, holes, width filtering, and cross-chip/block behavior. Image-based
checks use the attributed real OEM sample. The upstream fixture name
create_toy_data is retained for compatibility; its implementation extracts real
sample imagery and labels.

## Fine-tuning and prediction

Fine-tuning uses fAIr's shared spatial splitter with label-aware exclusion and a
gap around test areas. The source area must be large enough for the default
training, validation, and test proportions after exclusion. Validation selects the
checkpoint; reported fine-tuned and baseline scores both use the untouched test
split. A supplied split JSON must contain nonempty, disjoint train_chip_names,
val_chip_names, and test_chip_names lists. Pixel metrics use known labels;
polygon metrics exclude partially annotated chips.

CLI training defaults match the published recipe: up to 30 epochs and one visit
per training chip per epoch. The one-epoch, six-sample command below is a short
workflow check.

```powershell
python -m models.open_ground_unet_resnet34.scripts.cli prepare-sample --out runs/sample_chips
python -m models.open_ground_unet_resnet34.scripts.cli train --checkpoint path/to/checkpoint.pt --chips runs/sample_chips/chips --labels runs/sample_chips/labels --epochs 1 --samples-per-epoch 6 --out runs/finetune
python -m models.open_ground_unet_resnet34.scripts.cli predict --onnx path/to/model.onnx --chips runs/sample_chips/chips --out runs/grounds.geojson
```

Production defaults join the supplied area before applying area, width, and
simplification rules. --no-finalize-output preserves boundary components for a
caller that will combine multiple batches; the terminal caller must finalize the
combined result. The fAIr offline pipeline handles block merging automatically.

## fAIr repository

From the repository root in a Linux environment, run:

```bash
just validate
docker build -f models/open_ground_unet_resnet34/Dockerfile --target test -t open-ground:test .
docker run --rm --entrypoint '' -e FAIR_FORCE_CPU=1 -v "$PWD:/workspace" -w /workspace open-ground:test python -m pytest -o addopts='' models/open_ground_unet_resnet34/tests --model-dir=models/open_ground_unet_resnet34
just setup
just build open_ground_unet_resnet34
just example open_ground_unet_resnet34
just test-serve open_ground_unet_resnet34
just try open_ground_unet_resnet34
```

## Narrow connections

`connection_width_m` controls optional trimming of thin branches and bridges.
Zero disables it. After comparing saved validation predictions, pass the same
selected value to all evaluations and predictions, for example:

```bash
python -m models.open_ground_unet_resnet34.scripts.cli predict --onnx path/to/model.onnx --chips runs/sample_chips/chips --connection-width-m 3 --out runs/grounds-cleaned.geojson
```

Cleanup runs after joining all fragments. Resulting pieces individually pass
area and width filters. It can remove narrow entrances and round corners;
inspect several validation areas before choosing a default. Reference labels
are not cleaned to make predictions score better. Raw pixel scores are unchanged.
The research notebooks include a saved-prediction comparison at 0, 3 and 5 m.

Browser prediction exposes Resolution, Confidence, Min Area M2, and Connection
Width M. Minimum interior width is fixed at 15 m; simplification is 0.16 m.
Confidence and area apply to both ground categories. Training exposes epochs,
batch size, learning rate, and validation ratio; the test ratio and split seed
retain their code defaults.

## Polygon evaluation

Export georeferenced reference and predicted polygons separately for each ground
category, with the same coordinate system. Use only completely annotated areas
for object precision and recall. Keep private reference geometry local.

```bash
uvx polymetrics==0.2.2 truth.geojson predictions.geojson --iou 0.5 --no-map --json
```

The release evaluation uses EPSG:32645 and the default area/width filters with
connection cleanup disabled. Saved argmax masks have no probability confidence,
so the report excludes confidence-ranked mAP. New cleanup settings require a
new polygon comparison; they do not change raw pixel metrics.
