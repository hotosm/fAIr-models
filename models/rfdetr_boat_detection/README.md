# Coastal Boat Detection

## Overview

This fAIr model detects boats in high-resolution RGB aerial imagery, mostly from drones. The output is a GeoJSON box polygon in WGS84 with a boat class and a confidence score for each retained detection. The model was prepared for mapping boats on beaches, at landing sites and in nearshore waters.

### Project background

Knowing where boats are present along the coast can support fisheries mapping, research on coastal livelihoods and humanitarian planning. This project developed an open workflow to detect and map boats in high-resolution aerial imagery.

The work builds on fAIrSwipe – Boats and fishing, Pemba Island, Tanzania. In that project, boats were mapped using OpenAerialMap imagery, contributions from MapSwipe volunteers and expert review.

This project extended this work to other coastal areas. Aerial imagery was sourced, training data were prepared, and detection models were compared. The selected RF-DETR Base model was evaluated on held-out areas within regions represented in the training data. An inference package was prepared for the Humanitarian OpenStreetMap Team's fAIr platform.

## Architecture

RF-DETR Base was fine-tuned for one class, boat. For fAIr prediction, 256 × 256 pixel tiles are assembled into an image. Inference is run on 512 × 512 pixel windows with 128 pixels of overlap. Each window is resized to 560 × 560 pixels and normalized with ImageNet statistics. The ONNX graph takes a float32 tensor of shape 1 × 3 × 560 × 560 and returns normalized box coordinates and logits. After confidence filtering, non-maximum suppression at IoU 0.5 is applied to overlapping detections. Output features use class value 1 for boats.

The V2 ONNX artifact is 115,860,437 bytes. Its SHA-256 is recorded below. [Pinned ONNX artifact](https://huggingface.co/panoramicgeospatial/rfdetr-boat-detection/resolve/9e313f583af8aa19e336c49fd4a2fc35258d3626/rfdetr-base-boats-world-v2.onnx)

`94f2efc2085481b4834e2a12b0ffb1d05cdf5640ffeffea0eb7d8a0a12998a8a`

## Pretraining and data

Training started from the RF-DETR Base checkpoint pretrained on Microsoft COCO. The architecture uses a DINOv2 backbone. Fine-tuning used 1,331 chips and 3,756 boxes. The V2 dataset contains 1,544 chips and 4,285 boxes across Pemba Island and other coasts, including the held-out evaluation data. The nominal projected chip spacing is approximately 0.1493 m per pixel. Native imagery resolution varies by scene. [RF-DETR paper](https://arxiv.org/abs/2511.09554) · [DINOv2 paper](https://arxiv.org/abs/2304.07193)

## Accuracy

The V2 test set contains 213 chips and 529 boat annotations. Precision, recall and F1 use one-to-one matching at IoU 0.5 and confidence 0.390810, selected by five-fold cross-validation on the training data. AP50 summarizes the precision-recall curve across confidence thresholds.

| Test area | Chips | Boat annotations | AP50 | F1 |
| --- | ---: | ---: | ---: | ---: |
| Overall | 213 | 529 | 0.8928 | 0.8795 |
| Pemba Island | 109 | 296 | 0.9051 | 0.9097 |
| Other coasts | 104 | 233 | 0.8775 | 0.8426 |

Overall precision was 0.8897 and recall was 0.8696. AP75 was 0.5747 and mAP50–95 was 0.5377. The 95% spatial-block bootstrap intervals were 0.8327–0.9281 for AP50 and 0.8189–0.9158 for F1. An independent CPU replay of the V2 ONNX artifact reproduced AP50 and F1 to four decimal places.

The original technical report also records polygon scores from the fAIr package at the same operating threshold. With polymetrics 0.2.2, it reported AP50 of 0.851, F1 of 0.883 and mean IoU of 0.804. Those scores use the confidence-filtered package output.

## Limitations

- The evaluation covered held-out areas within regions represented in the training data. Six non-Pemba source files contributed chips to both training and test, and 41 retained test chips had labels revised through review guided by an earlier model. Performance on coasts outside the training regions remains unverified.
- With the same test chips and their original labels, V2 AP50 was 0.8224. The comparison of V1 and V2 on the corrected labels did not establish a V2 training gain.
- Boat detections can support fisheries mapping when combined with local knowledge about how vessels are used. The output contains a single boat class.
- Performance depends on native imagery resolution and quality. Closely spaced boats may be merged. At an interior window edge, a partial box can be retained in place of a full box. Source imagery at coarser zooms can take much longer to process when upsampled. Use the tested zoom 20 configuration.

## Usage

The package supports prediction only. The Pemba preview was configured for OpenAerialMap zoom 20. A lower confidence threshold can increase recall and false positives. Large areas can be processed in blocks with the batch inference image when that image is available.

The original report measured warm preview requests at approximately 6.2–6.6 seconds on 2 CPUs and 3 GiB of memory. These are measurements of the original package. The replacement package should be checked in the target fAIr environment.

## Project team

- **Erick Mulama Shituku — Project Lead and Principal Investigator.** Conceived and led the project, coordinated the research, and led coastal imagery sourcing, geospatial data preparation, annotation and expert review. Led project infrastructure, model publishing, fAIr integration and the official submission.
- **Steve Firsake — GeoAI Technical Expert.** Led model engineering and training, and implemented the initial fAIr model package.
- **Lawrence Eric Ng'ang'a — Geospatial Research Expert.** Contributed to coastal imagery sourcing, geospatial data preparation, annotation and expert quality assurance.

The project acknowledges the Humanitarian OpenStreetMap Team, MapSwipe contributors, OpenAerialMap imagery providers and Roboflow for the RF-DETR architecture.

## Citation

Reference *Open GeoAI for Coastal Boat Detection and Fisheries Mapping* and the pinned V2 model release when using this detector. For the architecture, cite *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*. [Model release](https://huggingface.co/panoramicgeospatial/rfdetr-boat-detection/tree/9e313f583af8aa19e336c49fd4a2fc35258d3626) · [RF-DETR paper](https://arxiv.org/abs/2511.09554)

## Licence and data access

The integration code is prepared for release under AGPL-3.0-only. The published V2 weights are marked Apache-2.0. The V2 model release contains the ONNX artifact and model documentation. Evaluation data will be distributed separately once scene attribution and redistribution terms have been confirmed.
