---
icon: lucide/home
---

# fAIr Models

Model registry and ML pipeline orchestration for [fAIr](https://github.com/hotosm/fAIr).

---

`fair-py-ops` is the Python package model developers install to build
[ZenML](https://zenml.io/) pipelines, validate
[STAC](https://stacspec.org/) items, and test the full workflow locally
before submitting to the fAIr platform.

## fAIr

fAIr is [HOT](https://www.hotosm.org/)'s platform for extracting features (buildings, roads,
trees) from very high resolution aerial imagery, for disaster response and humanitarian use. This
repository holds its model registry and pipelines.

## Key concepts

| Concept        | Description                                                                                                                                         |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base model     | A pretrained model added by pull request, such as DINOv3 ConvNeXt buildings                                                                         |
| Local model    | A fine-tuned model produced by a ZenML pipeline on user data                                                                                        |
| STAC catalog   | The model/dataset registry using [MLM](https://github.com/stac-extensions/mlm) and [Version](https://github.com/stac-extensions/version) extensions |
| ZenML pipeline | Orchestrated training and inference workflows                                                                                                       |

## Quick links

- :lucide-rocket: [Getting started](getting-started.md): install, run example, understand the workflow
- :lucide-blocks: [Architecture](architecture.md): STAC catalog structure, flows, infrastructure
- :lucide-box: [Contributing a model](contributing/model.md): add a model to fAIr
- :lucide-book-open: [API reference](reference/index.md): Python package documentation
- :lucide-clock: [Changelog](changelog.md): release history
