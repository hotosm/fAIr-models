# dinov2-roof-material

## Overview

Gives each building footprint one roof material: metal, concrete, tiles, thatch, sheeting (plastic or canvas) or other. "Other" holds wood, asbestos, slate, glass and asphalt, and buildings without a roof or under construction. The material is what can be seen from above, so thatch under a plastic cover counts as sheeting.

The model needs imagery and building footprints; it does not find buildings. The footprints come from OpenStreetMap or from your own GeoJSON file.

Check its answers before anything goes into OpenStreetMap. The model was trained on 16,818 labelled roofs in Kakuma (Kenya), Kampala (Uganda), Monrovia (Liberia), Nacala (Mozambique) and Dar es Salaam (Tanzania). Anywhere else, other parts of Dar es Salaam included, fine-tune it on local labels first.

The map opens in Nacala. Most roofs there were in the training data, so that view, like the sample dataset cut from it, is a demonstration and not a test.

## Architecture

For each footprint, the model looks at a square cut from the imagery: 1.6 times the building's longest side and at least 24 m wide, resized to 224 x 224 pixels. A DINOv2 ViT-S/14 with registers gives scores for the whole square and for each of its 16 x 16 patches. The patch scores under the roof are averaged and added to the scores of the square.

The result is a GeoJSON `FeatureCollection` with the footprints the model could answer, each with three properties: `roof_material` (0 metal, 1 concrete, 2 tiles, 3 thatch, 4 sheeting, 5 other), `confidence` (0 to 1) and `osm_id` (null when the footprint has none). The [fair-rooftop](https://github.com/OmdenaAI/HOTOSM-fAIr-RoofTop) library does the work; this folder connects it to fAIr.

## Pretrained source

The backbone is Meta's DINOv2, pretrained on LVD-142M web images. The whole model was then trained on roofs from three public datasets: [KakumaAerial](https://doi.org/10.5281/zenodo.14607339), [Nacala-Roof-Material](https://arxiv.org/abs/2406.04949) and the [Open Cities AI Challenge](https://source.coop/open-cities/ai-challenge) (Kampala, Monrovia and Dar es Salaam). Their terms are under [License](#license).

## Accuracy

**In the training places.** The base model names the right material for 93.0% of 3,201 test roofs, with a macro F1 of 0.890, the mean of the six F1 scores below. F1 goes from 0 to 1; missed roofs and wrong answers both lower it. The test roofs lie in zoom 17 tiles, about 300 m wide, that were kept out of training and out of the choice of the final weights. The scores are at zoom 19, about 0.3 m per pixel, with every roof answered, however unsure the model was.

|            | Metal | Concrete | Tiles | Thatch | Sheeting | Other |
| ---------- | ----- | -------- | ----- | ------ | -------- | ----- |
| Test roofs | 1,393 | 310      | 273   | 867    | 122      | 236   |
| F1         | 0.961 | 0.953    | 0.965 | 0.928  | 0.683    | 0.849 |

These scores lean on a label check: a sample of roofs was judged on the photo, and a filter extended the verdicts to the rest.

- **Dar es Salaam.** The labels there are noisy, so only the 548 roofs that passed the check are in the test. They are 285 of the 310 concrete and 263 of the 273 tiles roofs, so those two F1 scores rest almost only on checked roofs. Accuracy is 98.4% on these 548 roofs and 91.9% on the other 2,653. Who judged the sample is not recorded.
- **Kakuma.** Some labels name what is under a plastic cover. The check rejected 119 test labels (112 thatch, 7 sheeting), but the scores above still count them. Without them, on 3,082 roofs, accuracy is 0.957 and macro F1 is 0.940. Here an AI model judged the sample and no person confirmed it, so fAIr shows the lower score.

In Nacala alone, 94.1% of 1,375 test roofs are right at zoom 19 and 94.8% at zoom 20.

**Outside its training areas.** The base model is much weaker there, also at zoom 19.

| Test roofs                                      | Roofs | Metal roofs | Accuracy | Macro F1 |
| ----------------------------------------------- | ----- | ----------- | -------- | -------- |
| Nairobi (Kenya) and Stellenbosch (South Africa) | 551   | 66%         | 0.744    | 0.358    |
| Accra (Ghana)                                   | 3,470 | 86%         | 0.857    | 0.271    |
| Other parts of Dar es Salaam, checked labels    | 3,618 | 82%         | 0.714    | 0.407    |

Always answering "metal" would reach an accuracy equal to the share of metal roofs. In Accra and the rest of Dar es Salaam, the base model's accuracy is lower. Macro F1 is over the materials with at least 20 roofs.

**After fine-tuning.** The fine-tune example is part of Dandora in Nairobi, with 332 labelled roofs. The base and the fine-tuned model answer the same roofs at zoom 19, with the default settings.

|                                          | Base  | Fine-tuned |
| ---------------------------------------- | ----- | ---------- |
| 68 validation roofs, accuracy            | 0.809 | 0.956      |
| 68 validation roofs, macro F1            | 0.804 | 0.921      |
| 304 roofs elsewhere in Nairobi, accuracy | 0.737 | 0.799      |
| 304 roofs elsewhere in Nairobi, macro F1 | 0.420 | 0.401      |
| The same, metal and concrete only        | 0.715 | 0.802      |

These runs used the tiles as the imagery server sends them. fAIr compresses the tiles once more (JPEG, quality 75), for training and for predictions. On those, `just try` shows accuracy going from 0.765 to 0.971 and macro F1 from 0.754 to 0.951 on the same 68 validation roofs. In the training places it matters little: with their tiles compressed the same way, the base model scores 0.929 and 0.890 on the 3,201 test roofs, instead of 0.930 and 0.890.

The validation scores flatter the fine-tuned model a little, because the best training round is chosen on those roofs. So does the gain on the 304 roofs, because we picked this example with their help. The macro F1 of 0.420 averages four materials, two of which, sheeting and "other", have only 2 test roofs each. It falls because the fine-tuned model misses the one "other" roof that the base model got right.

We fine-tuned on six areas in Nairobi and Stellenbosch, at zoom 19 only. All six gained accuracy on other roofs of the same town, but in only three is the gain clearly more than chance. Training took one to two minutes on a T4 graphics card and about 4 GB of its memory; a card with 4 GB in total was not enough. Without a graphics card, the default batch size of 64 needs almost all of the 8 GB that a local fAIr allows; [Usage](#usage) has a command that needs less.

## Limitations

- **Concrete read as metal.** In new towns this is the main error: 66 of 130 concrete roofs in Nairobi and Stellenbosch. After the Dandora fine-tune, the opposite error grows there: more roofs tagged as metal in OpenStreetMap come out as concrete.
- **Tiles and sheeting in new towns.** The base model got none of Stellenbosch's 34 tiles and 20 sheeting roofs right.
- **Asbestos and other materials read as metal.** 31 of the 236 "other" test roofs.
- **Thatch read as sheeting in Kakuma.** 81 of 124 test roofs labelled thatch, many of which do look like plastic from above.
- **Touching roofs.** When a roof of another material is less than 0.5 m away, errors are more common, above all in new towns.
- **Forgetting.** A fine-tune learns only the materials in its labels. After a large one on 3,209 roofs without thatch, the F1 of thatch in the training places fell from 0.978 to 0.011 (checked labels only, unlike the 0.928 above). Fine-tunes on about 250 roofs, at zooms 19 and 20 together, kept it at 0.94 or more. The fine-tuned model is also less sure of materials that were not in its labels, so buildings go missing. After the Dandora fine-tune, the map's first view in Nacala shows 292 buildings at the default `confidence_threshold` of 0.5, instead of 407. At 0.3 it shows 428.
- **Zoom.** Use zoom 19 or 20. At zoom 18 the model answers less reliably, as it was not trained there; we did not measure how well. In Banepa (Nepal), many roofs that look like concrete came back as metal. Fine-tuning takes only zoom 19 and 20.
- **Shifted outlines.** The model looks where the footprint is. Some OpenStreetMap outlines lie a metre or two off the photo, in Nacala for example, so a small building can be graded partly on the ground beside it.
- **Missing buildings.** A building is left out when the model is less sure than `confidence_threshold`, or when less than 90% of its roof is on the imagery. A large area is predicted in blocks, and a very wide building (about 200 m at zoom 19, 100 m at zoom 20) can be missing at the edge of a block. Polygons longer than 500 m, such as the outline of the area, are left out, so a file with only such an outline gives an empty map.

## Usage

To fine-tune, label a few hundred roofs, spread over at least two zoom 18 tiles (each about 150 m wide), with every material you want on the map. The labels can be OpenStreetMap buildings with a `roof:material` tag that has one of the values listed in the [model's item](https://github.com/hotosm/fAIr-models/blob/develop/models/dinov2_roof_material/stac-item.json), or your own polygons with one of the six names above, such as `metal`, in a `class` property. Whole tiles are kept out of training to score the model; if no training round beats the base model on them, you get the base model back.

For a prediction, `buildings_geojson_uri` takes an `https://` link to your own footprints: a GeoJSON file with the building outlines as polygons, longitude first, then latitude, in degrees. A file with only points or lines gives an error, a file without any features an empty map. Left empty, the model uses the OpenStreetMap buildings in the area. A lower `confidence_threshold` shows more buildings and more errors.

To try the model in a local fAIr, fine-tuned on the Dandora example:

```bash
just try dinov2_roof_material
```

On a computer without a graphics card, use a smaller batch size:

```bash
just try dinov2_roof_material --overrides '{"batch_size": 32}'
```

On a laptop processor, that trained for 24 minutes and used about 5 GB of memory. On the 68 validation roofs it reached an accuracy of 0.956 and a macro F1 of 0.938.

[Trying a model in fAIr](https://hotosm.github.io/fAIr-models/contributing/model/#trying-a-model-in-fair) lists what this needs. The example's labels come from HOT's [roof type dataset](https://huggingface.co/datasets/hotosm/fAIr-guru-td-roof-type/tree/edc705844e79f0f0da56116870dcdede80328edf). Its imagery is HOT's too, from OpenAerialMap.

## Citation

```bibtex
@article{oquab2023dinov2,
  title   = {DINOv2: Learning Robust Visual Features without Supervision},
  author  = {Oquab, Maxime and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and Vo, Huy and Szafraniec, Marc and Khalidov, Vasil and others},
  journal = {arXiv preprint arXiv:2304.07193},
  year    = {2023}
}

@article{guthula2024nacala,
  title   = {Nacala-Roof-Material: Drone Imagery for Roof Detection, Classification, and Segmentation to Support Mosquito-borne Disease Risk Assessment},
  author  = {Guthula, Venkanna Babu and Oehmcke, Stefan and Chilaule, Remigio and Zhang, Hui and Lang, Nico and Kariryaa, Ankit and Mottelson, Johan and Igel, Christian},
  journal = {arXiv preprint arXiv:2406.04949},
  year    = {2024}
}

@inproceedings{gupta2025kakuma,
  title     = {Mapping Refugee Camps with AI: A Benchmark Dataset and Baseline Models for Humanitarian Applications},
  author    = {Gupta, Amrita and Ortiz, Anthony and Nsutezo, Simone Fobi and Kebut, Duncan and Iyer, Seema and Dodhia, Rahul and Lavista Ferres, Juan M.},
  booktitle = {2025 IEEE/CVF Winter Conference on Applications of Computer Vision Workshops (WACVW)},
  pages     = {480--488},
  year      = {2025},
  doi       = {10.1109/WACVW65960.2025.00059}
}

@misc{gfdrr2020opencities,
  title     = {Open Cities AI Challenge Dataset},
  author    = {{GFDRR Labs}},
  publisher = {Radiant MLHub},
  year      = {2020},
  doi       = {10.34911/rdnt.f94cxb}
}
```

## License

The [weights](https://huggingface.co/OmarHelmy/fair-rooftop) are CC BY-SA 4.0, because Nacala imagery is. They build on DINOv2, which is Apache-2.0. The training data has separate terms for imagery and roof labels:

| Training data                     | Creator                            | Imagery      | Roof labels             |
| --------------------------------- | ---------------------------------- | ------------ | ----------------------- |
| Nacala-Roof-Material              | Guthula et al., #MapeandoMeuBairro | CC BY-SA 4.0 | ODbL 1.0                |
| KakumaAerial (dataset: CC BY 4.0) | Gupta et al.                       | CC BY 4.0    | OpenStreetMap, ODbL 1.0 |
| Open Cities, Kampala and Monrovia | GFDRR Labs                         | CC BY 4.0    | ODbL 1.0                |
| Open Cities, Dar es Salaam        | GFDRR Labs                         | ODbL 1.0     | ODbL 1.0                |

The labels in the sample and in the fine-tune example are © OpenStreetMap contributors, ODbL 1.0. The sample's photo is by #MapeandoMeuBairro, IHE Delft, LVIA and CMCN, CC BY-SA 4.0; the example's is CC BY 4.0. The fair-rooftop library is MIT, and the code in this folder is AGPL-3.0-only, like the rest of this repository.
