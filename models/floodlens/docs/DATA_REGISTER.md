# FloodLens dataset register

C-Earth Intelligence prepared one Maxar Open Data visual RGB tile per event. All 13 have three 8-bit channels and a 0.305176 m output grid. Catalogue ground sample distance (GSD) describes acquisition detail. The links identify the source tiles. Dates refer to acquisition in UTC.

| Split | Event | Acquisition date | Platform | GSD (m) | EPSG | Catalogue ID | Accepted chips | Mixed chips |
|---|---|---|---|---:|---:|---|---:|---:|
| Training | Brazil-Flooding-May24 | 2024-05-07 | WV02 | 0.51 | 32722 | [10300100FACC3E00](https://maxar-opendata.s3.amazonaws.com/events/Brazil-Flooding-May24/ard/22/213131133011/2024-05-07/10300100FACC3E00-visual.tif) | 5,032 | 16 |
| Training | Cyclone-Ditwah-Sri-Lanka-Nov-2025 | 2025-11-30 | WV03 | 0.36 | 32644 | [10400100B1570400](https://maxar-opendata.s3.amazonaws.com/events/Cyclone-Ditwah-Sri-Lanka-Nov-2025/ard/44/033313301002/2025-11-30/10400100B1570400-visual.tif) | 2,641 | 9 |
| Training | Cyclone-Senyar-Thailand-Nov-2025 | 2025-12-01 | WV02 | 0.55 | 32647 | [103001011FD12B00](https://maxar-opendata.s3.amazonaws.com/events/Cyclone-Senyar-Thailand-Nov-2025/ard/47/122202211133/2025-12-01/103001011FD12B00-visual.tif) | 1,348 | 8 |
| Training | Hurricane-Ian-9-26-2022 | 2022-09-30 | GE01 | 0.43 | 32617 | [105001002F19B100](https://maxar-opendata.s3.amazonaws.com/events/Hurricane-Ian-9-26-2022/ard/17/031331302111/2022-09-30/105001002F19B100-visual.tif) | 1,653 | 8 |
| Training | Libya-Floods-Sept-2023 | 2023-09-14 | WV02 | 0.5 | 32634 | [10300100EDD79100](https://maxar-opendata.s3.amazonaws.com/events/Libya-Floods-Sept-2023/ard/34/031311331110/2023-09-14/10300100EDD79100-visual.tif) | 4,080 | 58 |
| Training | southafrica-flooding22 | 2022-04-14 | WV03 | 0.33 | 32736 | [104001007602E200](https://maxar-opendata.s3.amazonaws.com/events/southafrica-flooding22/ard/36/213131031221/2022-04-14/104001007602E200-visual.tif) | 1,529 | 29 |
| Training | Sudan-flooding-8-22-2022 | 2022-09-02 | WV03 | 0.56 | 32637 | [104001007BB6D600](https://maxar-opendata.s3.amazonaws.com/events/Sudan-flooding-8-22-2022/ard/37/033131202113/2022-09-02/104001007BB6D600-visual.tif) | 1,726 | 14 |
| Training | Texas-Flooding-July-2025 | 2025-07-08 | WV02 | 0.58 | 32614 | [1030010116430E00](https://maxar-opendata.s3.amazonaws.com/events/Texas-Flooding-July-2025/ard/14/031313311231/2025-07-08/1030010116430E00-visual.tif) | 4,075 | 241 |
| Training | Typhoon-Kalmaegi-Nov-2025 | 2025-11-09 | WV03 | 0.51 | 32649 | [10400100B11A5F00](https://maxar-opendata.s3.amazonaws.com/events/Typhoon-Kalmaegi-Nov-2025/ard/49/033133211100/2025-11-09/10400100B11A5F00-visual.tif) | 1,721 | 7 |
| Validation | Hurricane-Melissa-Oct-2025 | 2025-11-02 | WV03 | 0.32 | 32618 | [10400100AF9F8800](https://maxar-opendata.s3.amazonaws.com/events/Hurricane-Melissa-Oct-2025/ard/18/033113202322/2025-11-02/10400100AF9F8800-visual.tif) | 3,472 | 37 |
| Validation | pakistan-flooding22 | 2022-09-03 | WV02 | 0.54 | 32642 | [10300100D9410100](https://maxar-opendata.s3.amazonaws.com/events/pakistan-flooding22/ard/42/031331320330/2022-09-03/10300100D9410100-visual.tif) | 4,923 | 347 |
| Test | cyclone-emnati22 | 2022-02-28 | GE01 | 0.51 | 32738 | [105001002A31C400](https://maxar-opendata.s3.amazonaws.com/events/cyclone-emnati22/ard/38/302000110300/2022-02-28/105001002A31C400-visual.tif) | 1,873 | 8 |
| Test | Floods-Spain-Oct24 | 2024-11-02 | WV02 | 0.47 | 32630 | [1030010107742A00](https://maxar-opendata.s3.amazonaws.com/events/Floods-Spain-Oct24/ard/30/120020121211/2024-11-02/1030010107742A00-visual.tif) | 752 | 0 |

## Supervision

The team digitised polygons in ArcGIS Pro and QGIS and exported 256 × 256 chips in ArcGIS Pro. Water covers visible open or pooled water, including permanent water. Clearly exposed land and damp pavement without pooling are non-water. Uncertain or unreviewed pixels remain outside supervision. The extent of assistance in the original QGIS work and inter-annotator agreement are undocumented.

| Meaning | Raster export code | Model target |
|---|---:|---:|
| Water | 1 | 1 |
| Non-water | 2 | 0 |
| Unlabelled | 0 | 255 (ignore) |

The audit counted 34,912 exported pairs. Removing 87 all-ignore masks leaves 34,825 labelled pairs and 1,014,827,759 labelled pixel observations. Chips can overlap. Counts measure repeated observations, not distinct ground area. A mixed chip contains annotations of both classes. A single-class chip may still show other features outside labelled areas.

The Ian integration sample uses revised polygons from an existing training location. Its field code preserves the original class ID. The field label is the integer model target. The class strings are water and non-water. Pixels outside polygons remain ignored. Never use this crop as an independent performance comparison.

The [Hurricane Melissa fine-tuning example](melissa/README.md) uses 64 XYZ tiles from a validation location. The source file contains 31 reviewed polygons. The local experiment excluded four polygons crossing split boundaries, leaving 27. This experiment did not change the original 13-event split or the base model weights.

## Source credit

Imagery © Maxar Technologies, [Maxar Open Data Program](https://registry.opendata.aws/maxar-open-data/). The collection metadata lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). C-Earth Intelligence cropped source imagery into chips and paired them with annotation masks. The team reprojected, resampled and compressed the Ian sample, prepared Melissa XYZ tiles, and added manual annotations and prediction overlays to the comparison figures. The table above links to each original source. Model-weight licensing is tracked separately in the [model README](../README.md).
