## What does this PR do?

-

## How to test?

<!-- Commands a reviewer runs, with the expected result. -->

## Model pull requests

<!-- Delete this section if the PR doesn't add or change a model. -->

Trainable models: area to fine-tune on, away from the base model's training data:

- Labels (link to a GeoJSON file, class in a `class` property or the property named here):
- Imagery (TMS URL with `{z}/{x}/{y}`, one per model input):
- Zoom:

Base model against fine-tuned model on held-out labels of that area:

| Metric | Base | Fine-tuned |
| ------ | ---- | ---------- |
|        |      |            |

Screenshots of both models' predictions on the same tiles:

- [ ] `just lint`, `just test` and `just validate` pass
- [ ] The model tests pass in the model's `test` image
- [ ] `just example <model>` and `just test-serve <model>` pass
- [ ] `just try <model>` finishes and both models predict in try-now
- [ ] I looked at both models' predictions on imagery before quoting a score
- [ ] The PR Checklist in `docs/contributing/model.md` is complete
