# AEDETR Mosquito Breeding Site Detection

## Overview

AEDETR screens RGB aerial and UAV imagery for potential mosquito breeding sites. It detects tires, waste and water
tanks, and returns the outline, class and confidence of each detection as GeoJSON. The base model was trained on 92
globally distributed [OpenAerialMap](https://openaerialmap.org/) (OAM) scenes and should be fine-tuned before it is used
in a place or with imagery that these scenes do not represent well.

The model supports local authorities in planning mosquito prevention and control by showing where a reviewer should look
more closely. It recognizes objects by their appearance only and cannot tell whether an object holds water or is an
actual breeding site.

## Architecture

AEDETR is an RF-DETR Medium detector for three classes, a real-time detection transformer that Roboflow derived from
LW-DETR through neural architecture search ([Robinson et al., 2025](https://arxiv.org/abs/2511.09554)). A DINOv2 ViT-S
backbone with 16-pixel patches and windowed attention encodes the image, and a projector combines four of its layers into
one feature map at 1/16 of the input resolution. A decoder with four layers turns 300 object queries into boxes and class
scores. The model has 33.5 million parameters, 23.7 million of them in the backbone and projector.

The input is an RGB image of 640 × 640 pixels, normalized with the ImageNet mean and standard deviation. From zoom 22 on,
each image joins 2 × 2 chips (512 pixels, about 19 m wide at the equator), because this is close to the 15 m cells of the
training data. A second grid, shifted by one chip, places an object that is cut at the edge of one image inside another.
Below zoom 22, each chip is one image, which covers the same 19 m at zoom 21. Missing chips stay black.

For each image, the model returns 300 boxes and their class scores. Boxes below the confidence threshold are dropped, and
overlapping boxes of a class are merged into one detection with the highest confidence among them. This joins the
duplicates from both grids as well as piles that were split into several boxes. An outline is therefore a rectangle or a
union of rectangles, not the exact shape of the object. The following examples show detections of each class.

|                                       Tires                                       |                                                Waste                                                |                               Water tanks                               |
| :-------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------------: | :---------------------------------------------------------------------: |
| ![Tires on a yard, detected one by one and as piles](images/prediction_tires.jpg) | ![Waste along the edges of an open field, detected as merged outlines](images/prediction_waste.jpg) | ![Five water tanks between rooftops](images/prediction_water_tanks.jpg) |

## Pretrained source

Training started from the COCO checkpoint of RF-DETR Medium published by Roboflow (`rf-detr-medium.pth`). The dataset
consists of 118 OAM scenes, most of them UAV imagery, which three annotators labeled in grid cells of 15 × 15 m. The
base model was trained on 92 of them, and the other 26 were held out for validation. In cells with tires, waste or water
tanks, each tire, water tank or pile received one bounding box (waste only as piles), and cells without these objects
were marked as background.

| World Bank region          | Scenes | Cells | Tires | Waste | Water tanks | Background cells |
| -------------------------- | -----: | ----: | ----: | ----: | ----------: | ---------------: |
| Sub-Saharan Africa         |     33 | 3,808 | 1,688 | 2,955 |         159 |              755 |
| Europe & Central Asia      |     25 |   676 |    79 |   144 |           0 |              502 |
| Latin America & Caribbean  |     20 | 1,420 |   388 |   287 |       1,368 |              325 |
| East Asia & Pacific        |     19 |   814 |    68 |   364 |         230 |              338 |
| North America              |     13 |   342 |    25 |    40 |           1 |              297 |
| South Asia                 |      6 |   359 |    28 |   196 |         270 |              113 |
| Middle East & North Africa |      2 |    40 |     0 |     0 |           0 |               40 |
| All                        |    118 | 7,459 | 2,276 | 3,986 |       2,028 |            2,370 |

Sub-Saharan Africa provides most tire and waste labels, while two thirds of the water tank labels come from Latin America
and the Caribbean, 724 of them from a single scene in La Paz, Honduras. Cells with water tanks were therefore dropped
once a scene exceeded 200 water tank labels. In 35 scenes, all cells are background, among them both scenes from the
Middle East and North Africa.

The base model was trained for 50 epochs with a batch size of 16, using flips, rotations, shifts, color jitter, blur,
noise, downscaling and JPEG compression as augmentations. A random zoom between 0.75 and 2.35 covers the scale of web map
tiles at zoom 21 and 22 between the equator and 48° latitude.

TODO: license of the training labels and imagery.

## Accuracy

### Base model

Scenes less than 5 km apart were grouped into one region to keep training and validation areas separate. Three runs were
trained, each validated on its own set of about 20 regions that overlaps neither with its training regions nor with the
validation regions of the other runs. On average, a validation set holds 24 scenes and 1,310 cells with 532 tires, 657
waste and 254 water tank labels. Each run uses the averaged weights (EMA) of its last epoch, so the validation data did
not select the model. The data splits of this item show the run of the published checkpoint, with the footprints of 92
training and 26 validation scenes. The test area is the Kirtipur scene in Nepal, which was not part of the dataset and
also contains the fine-tune example. Only the labeled cells inside a footprint were used.

| Class       | Confidence threshold | Precision | Recall |   F1 |
| ----------- | -------------------: | --------: | -----: | ---: |
| Tires       |         0.15 to 0.20 |      0.72 |   0.76 | 0.74 |
| Waste       |         0.25 to 0.30 |      0.71 |   0.75 | 0.73 |
| Water tanks |         0.20 to 0.45 |      0.82 |   0.72 | 0.77 |
| Mean        |                      |      0.75 |   0.74 | 0.75 |

The values are means over the three runs, not the scores of the published checkpoint alone. They use the group matching
described below with a coverage of 40 % and, for each class and run, the confidence threshold with the highest F1, which
makes them slightly optimistic. The default threshold of 0.25 is a compromise between the classes. The training imagery
most often has a resolution of 5 cm.

Scores differ between places. In one Maputo scene, 19 of the 36 water tank labels mark roof ventilators or skylights, and
the water tank F1 of that scene drops to 0.11.

### Fine-tuning test

La Paz, Honduras (OAM scene `6a65df43-0489-480f-8809-da721858cd21`) shows what labels from the target area can add. The
scene lies in the validation regions of one run, whose model had therefore not seen it. This model was fine-tuned on part
of the scene for 20 epochs, with a learning rate of 1e-4 and a fifth of it for the backbone. The remaining 93 cells with
118 labels were held out and scored with the group matching described below.

| Class       | F1 before | F1 after |
| ----------- | --------: | -------: |
| Tires       |      0.90 |     0.87 |
| Waste       |      0.66 |     0.70 |
| Water tanks |      0.81 |     0.88 |
| All         |      0.78 |     0.82 |

Water tanks and waste improved, while tires decreased slightly. With only 118 held-out labels, a few objects can explain
differences of this size. The test ran in the training code of the base model, and the defaults of this pipeline differ
from it (e.g., a base learning rate of 2e-4 that also applies to the backbone).

### Group matching

The labels treat clusters inconsistently: a pile of tires is labeled tire by tire in some cells and with one box in
others. One-to-one matching (e.g., mAP50) would count one predicted box around five labeled tires as a false positive and
five missed tires. Predictions and labels are therefore matched as groups, a rule taken from text detection
([DetEval](https://liris.cnrs.fr/Documents/Liris-2216.pdf), [TedEval](https://arxiv.org/abs/1907.01227)).

A prediction is correct if labels of its class cover at least 30 % of its area, and a label is found if correct
predictions cover at least 30 % of it, however many boxes that takes. This suits the labels: when touching labels were
merged, the original labels covered at least 40 % of the merged box in 97 to 99 % of cases. However, the rule is lenient.
A small box inside a pile counts as correct, and the scores show whether the model finds the right places, not whether it
counts the objects correctly.

After a fine-tune, precision, recall and F1 are reported for each class at the recommended confidence threshold.
The base model is scored on the same test images at its own default, which makes the difference between the two more
informative than the scores themselves. The test images select neither the epoch nor the threshold. However, only a
narrow gap (by default 1 chip, about 9 m at zoom 22) separates the test area from training chips that look similar, so
the scores may be higher than in a more distant place. Fine-tuning can shift the confidences, so the threshold with the
highest F1 over all classes on the validation images becomes the default of the fine-tuned model, if it beats the
previous default. The best threshold of each class is only logged.

## Limitations

- People, street stalls, rooftops and other objects that look similar may be detected as waste.
- Tires and water tanks are unevenly distributed across the training scenes, which may reduce the performance for both
  classes in other places.
- Performance may be lower in regions with few training scenes, particularly in the Middle East and South Asia.
- What counts as waste differs between regions. Construction debris, for example, may be waste in one place and reusable
  material in another, and the base model reflects the interpretation of its annotators.
- Clusters were labeled one by one or as a single box, so predicted boxes can differ from the labels even when the object
  is correct.
- Small or partly hidden objects may be missed, and results change with the resolution of the imagery. Below zoom 21, each
  image covers a larger area than in training, and objects appear smaller.
- A person should verify all detections before they are used to plan control measures.

The following examples show false positives and boxes that join several objects.

|                                   False positives                                    |                                                  Joined boxes                                                  |
| :----------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------------: |
| ![Round objects between garden beds, wrongly detected as tires](images/fp_tires.jpg) |  ![Tires on and around a roof, detected one by one and in larger boxes](images/bounding_box_errors_tires.jpg)  |
|      ![Bare ground on a field, wrongly detected as waste](images/fp_waste.jpg)       | ![Six water tanks on a roof, most of them joined into one outline](images/bounding_box_errors_water_tanks.jpg) |

## Usage

The preview opens at zoom 22 and allows zoom 21 and 22. Raising the confidence threshold (default 0.25) reduces false
positives, while lowering it finds more candidate objects. `just try aedetr_mosquito_breeding_sites` fine-tunes the model
on the example area in Kirtipur, Nepal, which the base model was not trained on, and shows both models in a local fAIr.

### Fine-tuning

The labels are polygons, each with the class `tires`, `waste` or `water_tank`; the training uses their bounding boxes.
Two connected areas are held out, by default about 10 % of the blocks of 4 × 4 chips for validation and 20 % for testing,
and chosen for an even share of each class. No image contains chips from more than one split. A gap around the test
area, by default 1 chip wide, is left out of the training and validation. From zoom 22 on, all images join 2 × 2 chips,
as in the prediction. The model trains on two such grids, the second shifted by one chip, while validation and test
cover each chip at most once. Training chips that are part of no complete 2 × 2 image are used with the missing chips in
black. The hyperparameter `single_chips` (default `false`) adds the single chips to the training images, which shows
objects larger but makes each epoch several times longer. Images without labels make up at most 20 % of the training
images (`max_background_share`); the ones that are kept are spread evenly over the area, and fully black images are left
out first. This shortens the training, and 1 keeps all images.

All parts of the model are trained, the backbone from a fifth of the learning rate, which decreases further towards its
first layers. The hyperparameter `freeze_backbone` (default `false`) keeps the backbone of the base model unchanged and
trains only the layers after it. Images with rare classes are repeated, and all images are varied with flips, rotations, a zoom of up to 1.4 and light changes in
color, blur and noise. After the training, the base model and every epoch are scored on the validation images with
the F1 described above, each at its best threshold, and the best one is kept. If no epoch beats the base model, the
fine-tuned model keeps the base weights. The epochs need about 540 MB of disk space each during the training.

### Labels for fine-tuning

Every visible object of the three classes (tires, waste, water tanks) needs a label on every chip. The training treats
everything unlabeled as background, so a visible object without a label teaches the model to ignore its class. Chips
that show none of the classes need no label and are used as background examples.

- Define what counts as waste in the target area before labeling, including unclear cases such as construction debris, and
  share this definition with all annotators.
- Decide whether objects in a cluster are labeled one by one or with one outline, and keep to it.
- Include enough examples of each class that matters locally.
- Add chips with objects that the model may confuse with waste (e.g., people, street stalls, rooftops) and leave these
  objects unlabeled.

## Citation

```bibtex
@software{langer2026aedetr,
  title     = {GIScience/mosquito-breeding-site-detection-for-fair: V1.0.0 Global AEDETR},
  author    = {Langer, Clemens and Szamek, Levi},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25833448},
  url       = {https://doi.org/10.5281/zenodo.25833448}
}
```

AEDETR is based on RF-DETR:

```bibtex
@article{robinson2025rfdetr,
  title   = {RF-DETR: Neural Architecture Search for Real-Time Detection Transformers},
  author  = {Robinson, Isaac and Robicheaux, Peter and Popov, Matvei and Ramanan, Deva and Peri, Neehar},
  journal = {arXiv preprint arXiv:2511.09554},
  year    = {2025}
}
```

## License

The model weights are released under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The code in
this directory is licensed under [AGPL-3.0-only](https://github.com/hotosm/fAIr-models/blob/develop/LICENSE).
