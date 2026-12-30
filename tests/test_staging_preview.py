import itertools
import json
from pathlib import Path

import httpx
import pytest
import staging_preview
from fair_client import StepError

from tests.test_try import FakeApi

SHA = "a" * 40


def _previews(*entries: tuple[int, str]) -> dict:
    return {"backend": {"previewModels": [{"pr": pr, "sha": "old", "name": name} for pr, name in entries]}}


def test_update_replaces_the_pull_requests_entries_and_sorts_them() -> None:
    previews = staging_preview.StagingPreview(9, SHA, ["unet", "my_model"]).with_entries(
        _previews((9, "unet"), (5, "dino"))
    )

    assert previews["backend"]["previewModels"] == [
        {"pr": 5, "sha": "old", "name": "dino"},
        {"pr": 9, "sha": SHA, "name": "my_model"},
        {"pr": 9, "sha": SHA, "name": "unet"},
    ]


def test_update_without_a_sha_removes_the_pull_request() -> None:
    previews = staging_preview.StagingPreview(9).with_entries(_previews((9, "unet"), (5, "dino")))

    assert previews["backend"]["previewModels"] == [{"pr": 5, "sha": "old", "name": "dino"}]


def test_update_refuses_a_model_another_pull_request_previews() -> None:
    with pytest.raises(StepError, match=r"models/dino \(PR 5\)"):
        staging_preview.StagingPreview(7, SHA, ["dino"]).with_entries(_previews((5, "dino")))


@pytest.mark.parametrize(("open_and_labelled", "expected"), [(True, "register"), (False, "skip")])
def test_update_writes_the_file_only_while_the_pull_request_wants_a_preview(
    monkeypatch, tmp_path: Path, open_and_labelled: bool, expected: str
) -> None:
    path = tmp_path / "previews.yaml"
    path.write_text(json.dumps(_previews()))
    monkeypatch.setattr(staging_preview.StagingPreview, "labelled", lambda preview: open_and_labelled)

    assert staging_preview.StagingPreview(9, SHA, ["unet"]).update(path) == expected
    assert bool(json.loads(path.read_text())["backend"]["previewModels"]) == open_and_labelled


def test_deprecate_releases_only_the_pull_requests_active_base_models(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(staging_preview, "COMMENT", tmp_path / "comment.md")
    api = FakeApi(
        [
            {"id": 1, "name": "unet-pr-9", "status": "active"},
            {"id": 2, "name": "unet-pr-9", "status": "archived"},
            {"id": 3, "name": "unet-pr-99", "status": "active"},
        ]
    )
    monkeypatch.setattr(staging_preview, "staging", lambda timeout_seconds: api)

    staging_preview.StagingPreview(9).deprecate()

    assert api.paths == ["/base-models/1/deprecate/", "/base-models/1/release-service/"]
    assert "no longer on staging" in (tmp_path / "comment.md").read_text()


def test_a_down_staging_is_noted_and_left_alone(monkeypatch, tmp_path: Path) -> None:
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    calls = []

    def refused(*args: object, **kwargs: object) -> None:
        calls.append(args)
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", refused)
    clock = itertools.chain([0.0, 0.0], itertools.repeat(100.0))
    monkeypatch.setattr("fair_client.time.monotonic", lambda: next(clock))
    monkeypatch.setattr("fair_client.time.sleep", lambda seconds: None)

    assert staging_preview.staging(timeout_seconds=1) is None
    assert len(calls) == 1
    assert "Staging is down" in summary.read_text()


@pytest.mark.parametrize("models", ['"unet"', "[1]", '["Unet"]', '{"a": 1}', '["../x"]'])
def test_models_must_be_a_list_of_folder_names(models: str) -> None:
    with pytest.raises(SystemExit):
        staging_preview.parse_arguments(["register", "9", "--sha", SHA, "--models", models])


def test_a_list_of_folder_names_and_a_commit_are_accepted() -> None:
    args = staging_preview.parse_arguments(["register", "9", "--sha", SHA, "--models", '["unet", "my_model"]'])

    assert args.models == ["unet", "my_model"]


@pytest.mark.parametrize(
    ("returncode", "expected"),
    [
        (
            0,
            "is ready to test: [`unet-pr-9`]"
            "(https://stage.ai.hotosm.org/try-fair?mappingMode=advanced&model=unet-pr-9&selectedModelId=unet-pr-9)",
        ),
        (
            1,
            "failed. See the [run](https://github.com/hotosm/fAIr-models/actions/runs/7) for the error.\n"
            "Registered: [`unet-pr-9`]",
        ),
    ],
)
def test_register_writes_a_comment_with_the_try_now_link_and_the_log(
    monkeypatch, tmp_path: Path, returncode: int, expected: str
) -> None:
    commands = []

    class Process:
        def __init__(self, command: list[str], **kwargs) -> None:
            commands.append(command)
            self.stdout = ["[5/9] register base model ok (3s)\n", "    base model unet-pr-9 active (category other)\n"]
            self.returncode = returncode

        def __enter__(self) -> "Process":
            return self

        def __exit__(self, *args) -> None:
            pass

    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "hotosm/fAIr-models")
    monkeypatch.setenv("GITHUB_RUN_ID", "7")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(staging_preview, "COMMENT", tmp_path / "comment.md")
    monkeypatch.setattr(staging_preview, "staging", lambda timeout_seconds: object())
    monkeypatch.setattr(staging_preview.subprocess, "Popen", Process)

    staging_preview.StagingPreview(9, SHA, ["unet"]).register()

    comment = (tmp_path / "comment.md").read_text()
    assert comment.startswith(f"Staging preview of {SHA[:7]} {expected}")
    assert "Sign in on https://stage.ai.hotosm.org" in comment
    assert "<details><summary>Run log</summary>" in comment
    assert "register base model ok" in comment
    assert commands[0][-1] == "--public"
