# Candidate Open Ground Identification

A U-Net model with a ResNet34 encoder for identifying and outlining candidate
open ground from RGB aerial imagery. Developed by NAXA, it provides a mapping
layer for disaster preparedness, response planning, and further humanitarian
open-space assessment.

## Purpose

Candidate open ground means a visibly open area of natural or developed ground
identified from imagery for further site review. It can include grass, bare
ground, and paved or compacted open areas. The model retains natural and
developed surfaces as separate categories, while distinguishing agriculture,
tree canopy, and other land cover.

Mapping these areas provides a starting inventory where open-space information
is missing or needs updating. It helps planners locate and prioritize areas for
assessment for emergency gathering, temporary shelter, relief distribution,
and logistics.

## Model development

The model uses an ImageNet-initialized encoder, was pretrained on OpenEarthMap,
and was then fine-tuned on reviewed Nepal/Tokha imagery and annotations. It
separates natural open ground, developed ground, agriculture, tree canopy, and
other land cover. Natural and developed ground areas can be considered candidate
open grounds; their surface categories are retained in separate polygon outputs.

OpenEarthMap pretraining used 584 training, 121 validation, and 121 test images
from 19 regions. Nepal/Tokha fine-tuning used a geographic partition of 77
training, 11 validation, and 12 test scenes, with 3,773 supervised training chips.
The released checkpoint was selected at epoch 15 using validation macro-site IoU
for the natural-ground class (`candidate_open_ground`).

OEM pretraining regions: Accra, Baybay, Chiang Mai, Chisinau, Christchurch,
Cox's Bazar, Dar es Salaam, Dhaka, Dowa, Kagera, Kinshasa, Lohur, Monrovia,
Ngaoundere, Niamey, Soriano, Svaneti, Tonga, and Zanzibar. Each region contributed
to training, validation, and test; those splits evaluate within-region
performance. Source-area outlines for both stages are provided in
[`splits.geojson`](splits.geojson); the file contains geographic footprints only. Historical OEM split footprints include small
areas of shared labeled imagery; no independent OEM accuracy is reported here.
The Nepal evaluation footprints do not intersect the OEM source areas and are
more than 500 metres from the Nepal training and validation footprints.

## Inputs and outputs

The model processes native 256 x 256 RGB windows at 0.08 m/pixel, with ImageNet
normalization. Larger images are processed in aligned windows without resizing.

Predicted natural and developed ground regions are converted to georeferenced
candidate polygons. Connected fragments of the same surface category are joined
across windows, then filtered using a minimum area of 420 square metres and a
minimum interior width of 15 metres. Polygon boundaries are simplified by
0.16 metres, preserving holes and topology. Natural and developed categories
remain separate. The interior-width measurement is the diameter of the largest
inscribed circle.

Optional `connection_width_m` applies a disk opening in metres after all window
fragments have joined. It trims thin appendages and can split narrow bridges;
each resulting polygon must then pass the area and interior-width filters.
The opening is clipped to the original surface, preserving excluded holes.
It can round corners and remove narrow entrances. The default is zero (off);
compare 3 m and 5 m on validation imagery before choosing an operational value.
Reference labels and raw pixel metrics are not modified by this cleanup.

Weights are provided as a PyTorch checkpoint for model loading and further
fine-tuning, and as an ONNX model for inference. Class definitions and processing
settings are provided in `core/schema.json` and `core/config.py`; the published weights
include a separate `config.json`.

## Evaluation

Test results use the 12-scene Nepal/Tokha geographic partition. The following
pixel metrics describe the natural-surface class (`candidate_open_ground`)
before polygon filtering. Each metric is averaged equally across geographic
site groups where it is defined:

| Metric (macro-site) |  Value |
| ------------------- | -----: |
| IoU                 | 47.46% |
| Precision           | 59.86% |
| Recall              | 73.12% |
| F1                  | 61.07% |

IoU, precision, and F1 use all eight geographic site groups. Recall uses the
seven groups containing natural-ground reference pixels; it is undefined in
the remaining group. F1 is averaged from per-site F1 scores.

Overall segmentation scores across the land-cover classes use pooled pixels:

| Metric (pooled pixels) |  Value |
| ---------------------- | -----: |
| Pixel accuracy         | 75.43% |
| Mean class IoU         | 57.85% |

Mean class IoU averages class IoUs calculated from the pooled confusion matrix.
The class-specific scores above do not combine natural and developed ground.
Polygon scoring with polymetrics 0.2.2 on five completely annotated scenes
reproduced natural-ground precision 50.00%, recall 66.67%, and F1 57.14%
(2 matched, 2 unmatched predictions, 1 missed reference; IoU threshold 0.5).
No qualifying developed-ground reference polygons occur in those five scenes;
developed-ground object performance is therefore not estimated.

Detailed pixel and polygon results are in the published
[evaluation report](https://huggingface.co/naxa-developers/open-ground-unet-resnet34/blob/main/evaluation.json). The fAIr catalog
reports pooled class metrics; the macro-site table above gives equal weight to
each geographic group and therefore has different values.

Evaluation uses known pixels in image-reviewed annotations. The geographic test
partition was also used in an earlier window-size comparison.

## Use and interpretation

The Nepal fine-tuning targets high-resolution urban aerial imagery at
0.08 m/pixel. Predictions at other resolutions or in different landscapes need
local review. Developed ground can connect along pedestrian paths and roadside
strips; some roofs can also be assigned to that surface category. Optional
connection cleanup removes thin extensions but does not correct the surface
class of a broad region. Candidate polygons require local suitability checks.

To adapt the model, provide georeferenced RGB chips and reviewed class polygons,
then run the training pipeline. It reserves spatial train, validation and test
blocks, selects weights on validation and compares the adapted model with its
starting weights on test. Run the inference pipeline with the published ONNX
asset to obtain candidate polygons. `TESTING.md` gives the local commands.
Minimum interior width remains fixed at 15 m in the browser; confidence,
minimum area and connection cleanup are the prediction controls, alongside
fAIr's resolution selector.

## Data attribution and license

OpenEarthMap pretraining data are credited to the OpenEarthMap project
contributors and the original imagery providers listed in its
[source attribution table](https://open-earth-map.org/attribution.html).
Source imagery retains its provider-specific terms.

Nepal/Tokha imagery and reviewed annotations are credited to **NAXA**. These data
are private and are not distributed with the model.

The code submission includes a separate public OpenEarthMap Chiang Mai sample,
credited to UR Field Lab Chiang Mai and OpenEarthMap contributors under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reprojection,
resampling, compression, and label remapping are documented with that sample.

Code and model weights are released under **Apache-2.0**. This license does not
change the terms of the source datasets.

## Local annotations

Users can fine-tune a local copy with polygons for the ground classes they have
reviewed. Annotations may be incomplete: unmarked pixels remain unknown and are
excluded from the loss. Natural ground uses `candidate_open_ground`; developed
ground uses `pavement`. Other reviewed surface classes can also be supplied.
Pixel metrics describe the annotated pixels. Full-area detection precision and
object recall require complete reference coverage; partially annotated chips
are excluded from polygon scoring.

The public [fine-tuning example](finetune-example.json) uses OpenEarthMap test
scene `dhaka_36`, with AIGEO Center imagery and OpenEarthMap annotations under
CC BY 4.0. Its labeled area is outside the original training and validation
footprints. The example retains all reviewed surface categories and provides
public imagery tiles and [GeoJSON labels](finetune-labels.geojson).

## Using the candidates

Use the candidate polygons as a first mapping layer for GIS analysis and local
review. The next step is to assess terrain and slope, hazards, road access,
ownership, water and other services, followed by field verification and local
consultation. These checks support decisions about which areas are appropriate
for a particular humanitarian use.

Model: https://huggingface.co/naxa-developers/open-ground-unet-resnet34

References: [OpenEarthMap](https://open-earth-map.org/),
[U-Net](https://arxiv.org/abs/1505.04597),
[ResNet](https://arxiv.org/abs/1512.03385).
