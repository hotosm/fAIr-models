# Hurricane Melissa imagery for FloodLens

The [Hugging Face dataset](https://huggingface.co/datasets/cearthintelligence/FloodLens-Examples/tree/60725ef988439a69a6a2f29d219995ec17142a96/melissa/19) contains 64 RGB tiles covering an area in Jamaica after Hurricane Melissa. The [fAIr fine-tuning example](../finetune-example.json) pairs them with [31 reviewed polygons](../melissa-labels.geojson) marking 21 water areas and 10 non-water areas. Unlabelled pixels have no assigned class.

## Imagery and attribution

Imagery © Maxar Technologies, [Maxar Open Data Program](https://registry.opendata.aws/maxar-open-data/). WorldView-3 acquired the [source image 10400100AF9F8800](https://maxar-opendata.s3.amazonaws.com/events/Hurricane-Melissa-Oct-2025/ard/18/033113202322/2025-11-02/10400100AF9F8800-visual.tif) on 2 November 2025 at 15:46:40 UTC. The [dataset register](../docs/DATA_REGISTER.md) records the imagery licence as [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).

C-Earth Intelligence cropped, reprojected and tiled the source imagery for this example. The imagery attribution and licence apply to the imagery. See the [FloodLens model documentation](../README.md#credits-and-licensing) for separate information about code and model weights.

## Tile layout

The tiles form an 8 × 8 grid at zoom 19. Each PNG contains 256 × 256 RGB pixels. Paths follow the XYZ convention, with Y increasing southward.

| Field | Value |
| --- | --- |
| Relative path | `melissa/19/{x}/{y}.png` |
| X range, inclusive | 148795–148802 |
| Y range, inclusive | 235342–235349 |
| Example | [19/148797/235344.png](https://huggingface.co/datasets/cearthintelligence/FloodLens-Examples/resolve/60725ef988439a69a6a2f29d219995ec17142a96/melissa/19/148797/235344.png) |

## Interpreting the results

Hurricane Melissa was part of base model validation. Use this area to explore fine-tuning and check integration. It cannot establish performance on an unseen event. FloodLens maps visible water, which can include water present before the storm.

The [local adaptation experiment](../docs/melissa/README.md) excluded four polygons that crossed split boundaries. The [fAIr integration check](../docs/LOCAL_INTEGRATION.md) documents a separate one-epoch run on the Melissa example.
