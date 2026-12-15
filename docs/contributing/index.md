---
icon: lucide/heart-handshake
---

# Contributing

- Add a base model: see [Contributing a model](model.md) and [Model STAC item](model-item.md).
- Fix a bug or improve the `fair-py-ops` package or these docs.
- Report a problem or suggest a change in a [GitHub issue](https://github.com/hotosm/fAIr-models/issues),
  with the steps to reproduce a bug.

## Development setup

Install the [required tools](../getting-started.md#prerequisites), then:

```bash
git clone https://github.com/hotosm/fAIr-models.git
cd fAIr-models
just setup
```

## Working with a coding agent

[`AGENTS.md`](https://github.com/hotosm/fAIr-models/blob/develop/AGENTS.md) gives coding agents the
repository's rules and commands. Two [Agent Skills](https://agentskills.io/specification) in
[`.agents/skills/`](https://github.com/hotosm/fAIr-models/tree/develop/.agents/skills) cover model
work:

- `contribute-model`: add a base model or change one under `models/`
- `review-model`: review a model change before you open its pull request

Ask your agent to use the skill for the task. Confirm that the checks pass, look at the predictions
and open the pull request yourself. The [PR checklist](model.md#pr-checklist) applies.

## Pull requests

1. Fork the repository and branch from `develop`, with one concern per pull request. A model pull
   request changes one model directory.
2. Run `just lint`, `just test` and `just validate`.
3. Write commit messages in [Conventional Commits](https://www.conventionalcommits.org/) style; the
   `commit-msg` hook checks them.
4. Update the docs when behavior changes.
5. Open the pull request against `develop` and fill in the
   [pull request template](https://github.com/hotosm/fAIr-models/blob/develop/.github/pull_request_template.md).

[CI checks](model.md#ci-checks) lists the workflows a model pull request runs.

## License

Code you contribute to fAIr-models is licensed under
[AGPL-3.0-only](https://github.com/hotosm/fAIr-models/blob/develop/LICENSE). Code in a model
directory that comes from another project keeps its own license, in a `LICENSE` file in that
directory. Weights and training data keep their own licenses: the item's
[`license`](model-item.md#license) names the license of the weights, and the model README names
the license of the training data.
