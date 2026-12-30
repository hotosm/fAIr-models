# Working on fAIr-models

Guidance for coding agents and the people who use them. [Contributing a model](docs/contributing/model.md)
and [Model STAC item](docs/contributing/model-item.md) are the full model specification and win on any
detail they cover.

## Repository

- `fair/` is the `fair-py-ops` package: STAC builders and validators (`fair/stac/`), ZenML pipeline
  configuration (`fair/zenml/`), the ONNX serving runtime (`fair/serve/`), Knative manifests
  (`fair/infra/knative.py`), and the client the fAIr backend uses to register, train, promote and
  predict (`fair/client.py`).
- `models/<name>/` holds one base model: `pipeline.py`, `predict.py`, `stac-item.json`, `Dockerfile`,
  `Dockerfile.dockerignore`, `README.md`, `__init__.py`, `tests/`, and for a trainable model `sample/`,
  built with `fair dataset build --from-preview`.
- `infra/` holds the local compose stack and the Kubernetes deployment, `docs/` the published docs,
  and `scripts/` the validation and smoke-test entrypoints.

The four models under `models/` are the reference implementations. Copy the one closest to your task.

## Rules

1. Make the smallest change that solves the problem, without refactors, speculative options or
   unneeded dependencies.
2. Use standard fields first: STAC core, MLM (`mlm:*`) and declared extensions before any `fair:`
   field. A new `fair:` field cites the spec section that shows the gap.
3. Fail loudly. A bare `except`, or a fallback that hides an error, doesn't pass review.
4. Every test can fail for a real reason. When a test fails, fix its cause and leave the test unchanged.
5. Keep secrets out of the code. Credentials come from the environment.
6. This repository is public: keep internal hostnames, tokens and personal paths out of code, docs
   and commits.
7. `predict.py`, and every module of the model it imports, imports nothing from ZenML, MLflow,
   `fair.zenml` or `fair.client`. Live serving loads it from an image without them.

## Commands

| Command                   | Purpose                                               |
| ------------------------- | ----------------------------------------------------- |
| `just setup`              | dependencies, hooks, compose stack, local ZenML stack |
| `just lint`               | `ruff` fix and format, then `ty`                      |
| `just test`               | `pytest` for the `fair` package                       |
| `just validate`           | STAC item validation and model pipeline checks        |
| `just build <model>`      | build the model's `runtime` image                     |
| `just example <model>`    | register, fine-tune, promote and predict on the stack |
| `just test-serve <model>` | after `just example`, serve and call `POST /predict`  |
| `just try <model>`        | put the base and fine-tuned model in a local fAIr     |

`just lint`, `just test` and `just validate` pass without warnings before a change is ready.
`just example` runs the image `just build` made. Model tests run inside the model's `test` image:

```bash
docker build -f models/<model>/Dockerfile --target test -t <model>:test .
docker run --rm --entrypoint "" -e FAIR_FORCE_CPU=1 -v "$PWD:/workspace" -w /workspace \
  <model>:test python -m pytest -o addopts='' models/<model>/tests --model-dir=models/<model>
```

## Skills

`.agents/skills/` holds two [Agent Skills](https://agentskills.io/specification):

| Skill              | Use it to                                                                    |
| ------------------ | ---------------------------------------------------------------------------- |
| `contribute-model` | add a base model or change one under `models/`                               |
| `review-model`     | review a model change before opening its pull request, or review an open one |

## Done for a model change

1. `just lint`, `just test`, `just validate` and the model tests pass.
2. For a trainable model, `just build <model>`, `just example <model>` and `just test-serve <model>`
   pass.
3. For a trainable model, run `just down`, then `just try <model>`: it registers the base model,
   fine-tunes it and publishes the local model. Both models then predict in try-now at
   `http://localhost:8000/try-fair`.
4. For a trainable model, a fine-tune on labels from an area the base model didn't train on beats
   the base model on held-out labels. If it doesn't, suspect the fine-tuning first.
5. Look at the predictions on imagery before quoting a score.
6. Try-now returns within 60 seconds, cold start excluded, at every zoom and parameter value the
   try-now page allows, on 2 CPUs and 3 GiB.

## Splits and scores

Before quoting or approving a score, check:

1. Train, validation and test areas don't overlap, and test doesn't touch train or validation. Open
   the `splits` asset over the imagery: neighboring tiles share roofs, fields and light, so a test
   tile next to a training tile scores near copies.
2. Report the score from a test split that training never read, with `test_count`, and
   `test_chip_names` or a `test` area in `split_areas`, in `split_info`. Anything chosen on
   validation (best checkpoint, early stopping, a tuned threshold) makes a validation score
   optimistic.
3. Each split holds enough samples to score. With 68 samples, one sample moves accuracy by about
   1.5 points. A split that falls back to holding out single chips, because the data fits in one
   block, scores neighboring chips; record it as `random` in `strategy`.
4. A fine-tune that beats its base model by a wide margin on a few samples from the training scene
   may have learned that scene. Compare both on another area before trusting the gain.

## Pull requests

Branch from `develop` and target `develop`, one concern per pull request. A model pull request
changes one model directory, so CI can pick the model for its end-to-end test. Commit messages follow
Conventional Commits; the `commit-msg` hook runs commitizen. Fill in the pull request template.
Update the docs in the same pull request when behavior changes. The
[license section](docs/contributing/index.md#license) covers code, weights and training data.
