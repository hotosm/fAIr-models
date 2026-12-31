import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pytest

from fair.sample import pack_sample
from fair.stac.inputs import input_imagery_title
from tests.test_sample import ZOOM, write_sample

_spec = importlib.util.spec_from_file_location("try_script", Path(__file__).parent.parent / "scripts" / "try.py")
assert _spec is not None and _spec.loader is not None
try_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(try_script)


class FakeApi:
    base_url = "https://fair.example"

    def __init__(self, results: list | None = None, record: dict | None = None) -> None:
        self.results, self.record, self.posted, self.paths = results or [], record or {}, {}, []

    def get(self, path: str) -> dict:
        return {"results": self.results}

    def post(self, path: str, payload: dict | None = None) -> dict:
        self.posted.update(payload or {})
        self.paths.append(path)
        return {"id": 1}

    def wait(self, *args: object) -> dict:
        return self.record


TITILER = "https://titiler.example/cog/tiles/WebMercatorQuad/{z}/{x}/{y}@1x?url=https%3A%2F%2Fexample%2Fpost.tif"


@pytest.mark.parametrize(
    ("settings", "runtimes", "expected"),
    [
        ({}, {"runc": {}, "nvidia": {}}, True),
        ({"PIPELINE_STEP_RUNTIME": ""}, {"runc": {}, "nvidia": {}}, True),
        ({}, {"runc": {}}, False),
        ({"PIPELINE_STEP_RUNTIME": "runc"}, {"runc": {}, "nvidia": {}}, False),
    ],
)
def test_steps_use_the_gpu_only_when_nvidia_is_there_and_unset(settings, runtimes, expected) -> None:
    assert try_script.wants_gpu_steps(settings, runtimes) is expected


def test_bare_imagery_url_goes_to_the_only_input() -> None:
    assert try_script.imagery_by_input([TITILER], ["image"]) == {"image": TITILER}


def test_named_imagery_maps_each_input_in_model_input_order() -> None:
    imagery = try_script.imagery_by_input(["pre=https://pre/{z}/{x}/{y}", f"post={TITILER}"], ["post", "pre"])

    assert imagery == {"post": TITILER, "pre": "https://pre/{z}/{x}/{y}"}
    assert list(imagery) == ["post", "pre"]


@pytest.mark.parametrize(
    "values",
    [
        [TITILER],
        ["post=https://post/{z}/{x}/{y}"],
        ["post=https://a/{z}/{x}/{y}", "post=https://b/{z}/{x}/{y}", "pre=https://pre/{z}/{x}/{y}"],
        ["post=https://post/{z}/{x}/{y}", "before=https://pre/{z}/{x}/{y}"],
    ],
)
def test_imagery_that_does_not_name_every_input_once_is_refused(values: list[str]) -> None:
    with pytest.raises(try_script.StepError):
        try_script.imagery_by_input(values, ["post", "pre"])


def test_sample_imagery_and_zoom_come_from_the_packed_sample(tmp_path: Path) -> None:
    sample = tmp_path / "sample"
    write_sample(sample, columns=2, rows=1)
    pack_sample(sample / "stac-item.json")
    item = json.loads((sample / "stac-item.json").read_text())
    item["bbox"] = [85.1, 27.9, 85.2, 28.0]
    item["properties"].update({"keywords": ["building", "polygon"], "label:properties": ["class"]})
    item["links"] = [
        {"rel": "source", "href": "https://pre/{z}/{x}/{y}", "title": input_imagery_title("pre")},
        {"rel": "source", "href": "https://post/{z}/{x}/{y}", "title": input_imagery_title("post")},
    ]
    (sample / "stac-item.json").write_text(json.dumps(item))

    data = try_script.TrainingData.from_sample(tmp_path, ["post", "pre"])

    assert data.imagery == {"post": "https://post/{z}/{x}/{y}", "pre": "https://pre/{z}/{x}/{y}"}
    assert data.zoom == ZOOM
    assert data.geometry_types == ["polygon"]


def test_own_labels_send_every_geometry_type_they_hold(tmp_path: Path) -> None:
    labels = tmp_path / "trees.geojson"
    tree = {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [0.5, 0.5]}}
    group = {
        "type": "Feature",
        "properties": {},
        "geometry": {"type": "MultiPolygon", "coordinates": [[[[0, 0], [1, 0], [1, 1], [0, 0]]]]},
    }
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": [tree, group, tree]}))

    data = try_script.TrainingData.from_labels(labels, {"image": "https://t/{z}/{x}/{y}"}, 19, None)

    assert data.geometry_types == ["point", "polygon"]


def test_finetune_example_gives_its_imagery_and_downloaded_labels(tmp_path: Path, monkeypatch) -> None:
    model_dir = Path(__file__).parent.parent / "models" / "dinov3_damage"
    item = json.loads((model_dir / "stac-item.json").read_text())
    link = next(link for link in item["links"] if link["rel"] == try_script.FINETUNE_EXAMPLE_REL)
    labels = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"class": "destroyed"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[85.13, 27.88], [85.14, 27.88], [85.14, 27.9], [85.13, 27.88]]],
                },
            }
        ],
    }
    monkeypatch.setattr(try_script, "CACHE", tmp_path)
    monkeypatch.setattr(try_script.httpx, "get", lambda href, **kwargs: try_script.httpx.Response(200, json=labels))

    data = try_script.TrainingData.from_example(model_dir, link, ["pre", "post"])

    assert data.imagery["pre"].endswith("ids=6a92f09910691da75dd828c3")
    assert data.imagery["post"].endswith("ids=6a9fc8629626406760102f7d")
    assert json.loads(data.labels.read_text()) == labels
    assert data.bounds == (85.13, 27.88, 85.14, 27.9)
    assert data.zoom == 18
    assert data.class_property == "class"


def test_fine_tune_sends_the_example_class_map(tmp_path: Path) -> None:
    trial = _trial("dinov3_convnext_buildings", overrides=None, train_timeout=1)
    trial.base_model_id, trial.dataset_id, trial.class_map = "base", "dataset", {"class=yes": "building"}
    trial.api = FakeApi(record={"status": "completed", "local_model": 8})
    trial.fine_tune()

    assert trial.api.posted["class_map"] == {"class=yes": "building"}
    assert trial.local_model_row_id == 8


FAILED_RUN = {
    "status": "failed",
    "zenml_run_id": "run",
    "error": "Job for step `train_model` failed: Job has reached the specified backoff limit",
}


@pytest.mark.parametrize(
    ("record", "logs", "expected"),
    [
        (
            FAILED_RUN,
            [
                {"message": "Step `train_model` has started."},
                {"message": "Failed to run step `train_model`: out of memory"},
                {"message": "Failed to run step `train_model` after 2 retries."},
            ],
            "training failed: Failed to run step `train_model`: out of memory",
        ),
        (FAILED_RUN, [{"message": "Step `train_model` has started."}], f"training failed: {FAILED_RUN['error']}"),
        (
            FAILED_RUN,
            try_script.StepError("HTTP 500"),
            f"training failed: {FAILED_RUN['error']} (step logs unavailable: HTTP 500)",
        ),
        (
            {"status": "failed", "error": "Run failed; ZenML logged no error."},
            None,
            "training failed: Run failed; ZenML logged no error.",
        ),
        ({"status": "cancelled", "error": ""}, None, f"training cancelled: {try_script.WORKER_LOGS}"),
    ],
)
def test_failed_training_reports_the_failed_step_error(record, logs, expected) -> None:
    class LoggingApi(FakeApi):
        def get(self, path: str) -> Any:
            assert logs is not None, "an error that names no step needs no step logs"
            assert path == "/trainings/runs/run/logs/?step=train_model&tail=200"
            if isinstance(logs, Exception):
                raise logs
            return logs

    trial = _trial("dinov3_convnext_buildings", overrides=None, train_timeout=1)
    trial.base_model_id, trial.dataset_id, trial.class_map = "base", "dataset", {}
    trial.api = LoggingApi(record=record)

    with pytest.raises(try_script.StepError) as failure:
        trial.fine_tune()
    assert str(failure.value) == expected


@pytest.mark.parametrize(
    ("public", "expected"),
    [
        (True, ["/trainings/3/publish/", "/local-models/8/publish/", "/datasets/5/publish/"]),
        (False, ["/trainings/3/publish/"]),
    ],
)
def test_publish_makes_the_dataset_and_local_model_public_only_when_asked(public: bool, expected: list[str]) -> None:
    class PublishingApi(FakeApi):
        def post(self, path: str, payload: dict | None = None) -> dict:
            super().post(path, payload)
            return {"local_model_stac_id": "local"}

    trial = _trial("dinov3_convnext_buildings", public=public)
    trial.training_id, trial.dataset_row_id, trial.local_model_row_id = 3, 5, 8
    trial.api = PublishingApi()
    trial.publish()

    assert trial.api.paths == expected


def test_finetune_example_reads_develop_urls_into_this_repository_from_the_checkout(
    tmp_path: Path, monkeypatch
) -> None:
    model_dir = tmp_path / "models" / "m"
    model_dir.mkdir(parents=True)
    line = {"type": "LineString", "coordinates": [[85.5, 27.6], [85.6, 27.7]]}
    labels = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": line}]}
    (model_dir / "labels.geojson").write_text(json.dumps(labels))
    example = {
        "id": "local-example",
        "properties": {"dataset:zoom": 19, "label:properties": ["highway"]},
        "links": [{"rel": "xyz", "href": "https://tiles.example/{z}/{x}/{y}"}],
        "assets": {"labels": {"href": try_script.REPO_RAW + "models/m/labels.geojson"}},
    }
    (model_dir / "example.json").write_text(json.dumps(example))
    monkeypatch.setattr(try_script, "CACHE", tmp_path / "cache")

    def no_download(href: str, **kwargs: object) -> None:
        raise AssertionError(f"downloaded {href}")

    monkeypatch.setattr(try_script.httpx, "get", no_download)

    data = try_script.TrainingData.from_example(model_dir, {"href": "example.json"}, ["image"])

    assert data.imagery == {"image": "https://tiles.example/{z}/{x}/{y}"}
    assert data.zoom == 19
    assert data.class_property == "highway"
    assert data.geometry_types == ["line"]


def _trial(model: str, **args: object) -> Any:
    trial = try_script.Trial.__new__(try_script.Trial)
    defaults = {"labels": None, "imagery": None, "zoom": None, "class_property": None, "sample": False}
    trial.args = try_script.argparse.Namespace(**(defaults | args))
    trial.source = try_script.ModelSource.from_checkout(model, Path(__file__).parent.parent)
    return trial


def test_training_data_defaults_to_the_finetune_example(monkeypatch) -> None:
    monkeypatch.setattr(try_script.TrainingData, "from_example", classmethod(lambda cls, *args: "example"))

    assert _trial("dinov3_damage").training_data() == "example"


def test_training_data_uses_the_sample_when_asked(monkeypatch) -> None:
    monkeypatch.setattr(try_script.TrainingData, "from_sample", classmethod(lambda cls, *args: "sample"))

    assert _trial("dinov3_damage", sample=True).training_data() == "sample"


def test_training_data_without_a_finetune_example_stops(tmp_path: Path) -> None:
    model_dir = tmp_path / "models" / "chesapeake_rsc_v2"
    model_dir.mkdir(parents=True)
    item = json.loads((Path(__file__).parent.parent / "models" / "chesapeake_rsc_v2" / "stac-item.json").read_text())
    item["links"] = [link for link in item["links"] if link["rel"] != "fair:finetune-example"]
    (model_dir / "stac-item.json").write_text(json.dumps(item))
    trial = _trial("chesapeake_rsc_v2")
    trial.source = try_script.ModelSource.from_checkout("chesapeake_rsc_v2", tmp_path)

    with pytest.raises(try_script.StepError, match="doesn't link a fair:finetune-example"):
        trial.training_data()


def test_remote_registration_names_the_model_after_the_pr_and_falls_back_to_other() -> None:
    trial = _trial("dinov3_damage", remote=True, commit="c" * 40, target="123", category=None)
    trial.images, trial.endpoint = {"mlm:inference": "ghcr.io/hotosm/fair-models/dinov3_damage@sha256:1"}, ""
    trial.api = FakeApi([{"slug": "other"}], {"status": "active", "stac_item_id": "item", "error": ""})
    trial.register_base_model()

    posted = trial.api.posted
    properties = posted["stac_item"]["properties"]
    assert (posted["stac_item"]["id"], properties["mlm:name"]) == ("dinov3-damage-pr-123", "dinov3-damage-pr-123")
    assert posted["category"] == "other"
    assert "inference_endpoint" not in posted


@pytest.mark.parametrize("failure", ["unreachable", 502])
def test_waiting_keeps_polling_through_a_restarting_fair(monkeypatch, failure) -> None:
    api = try_script.FairApi("https://fair.example", "token", survives_restarts=True)
    answers = iter([failure, {"status": "running"}, {"status": "active"}])

    def get(path: str) -> try_script.httpx.Response:
        answer = next(answers)
        if answer == "unreachable":
            raise try_script.httpx.ConnectError("refused")
        if isinstance(answer, int):
            return try_script.httpx.Response(answer, request=try_script.httpx.Request("GET", path))
        return try_script.httpx.Response(200, json=answer, request=try_script.httpx.Request("GET", path))

    monkeypatch.setattr(api.http, "get", get)
    monkeypatch.setattr(try_script.time, "sleep", lambda seconds: None)

    assert api.wait("/base-models/1/", {"active", "failed"}, 60) == {"status": "active"}


def _connect(monkeypatch, head: str, answers: list[dict]) -> Any:
    trial = _trial("dinov3_damage", remote=True, commit="a" * 40, target="123", api="https://fair.example")
    monkeypatch.setenv("FAIR_TOKEN", "token")
    monkeypatch.setattr(try_script, "run", lambda *command, **kwargs: head)
    monkeypatch.setattr(try_script.FairApi, "poll", lambda api, path: answers.pop(0))
    monkeypatch.setattr(try_script.time, "sleep", lambda seconds: None)
    return trial


def test_remote_waits_until_fair_lists_the_pr_commit(monkeypatch) -> None:
    answers = [{"status": "unreachable"}, {"fair_models_revisions": ["b"]}, {"fair_models_revisions": ["b", "a" * 40]}]
    trial = _connect(monkeypatch, "a" * 40, answers)

    assert trial.connect() == f"https://fair.example runs {'a' * 40}"
    assert answers == []
    assert trial.api.survives_restarts


def test_remote_refuses_a_pr_that_moved_after_ci_built_it(monkeypatch) -> None:
    trial = _connect(monkeypatch, "b" * 40, [])

    with pytest.raises(try_script.StepError, match="moved"):
        trial.connect()


def test_local_waiting_stops_at_the_first_server_error(monkeypatch) -> None:
    api = try_script.FairApi("http://localhost:8000", "token")
    request = try_script.httpx.Request("GET", "http://localhost:8000/api/v1/base-models/1/")
    monkeypatch.setattr(api.http, "get", lambda path: try_script.httpx.Response(500, text="boom", request=request))

    with pytest.raises(try_script.StepError, match=r"HTTP 500 .*: boom"):
        api.wait("/base-models/1/", {"active"}, 0)


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        ([], "isn't listed"),
        ([{"stac": {"properties": {"fair:metrics": {"f1": 0.7}}}}], "lacks"),
    ],
)
def test_scores_stop_without_a_listed_model_or_its_baseline(results, expected) -> None:
    trial = _trial("dinov3_damage")
    trial.local_model_id, trial.api = "local", FakeApi(results)

    with pytest.raises(try_script.StepError, match=expected):
        trial.scores()


def test_scores_compare_each_fine_tuned_metric_with_the_base_model() -> None:
    trial = _trial("dinov3_damage")
    properties = {"fair:metrics": {"f1": 0.7, "iou": 0.6}, "fair:baseline_metrics": {"f1": 0.5}}
    trial.local_model_id, trial.api = "local", FakeApi([{"stac": {"properties": properties}}])

    assert trial.scores() == "f1: base 0.5, fine-tuned 0.7\n    iou: base None, fine-tuned 0.6"


def _git(repo: Path, *command: str) -> str:
    return try_script.run("git", "-C", str(repo), *command)


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch) -> Path:
    # A git hook run from a linked worktree exports GIT_DIR, which overrides -C and targets the real repository.
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    (tmp_path / "models" / "my_model").mkdir(parents=True)
    (tmp_path / "models" / "my_model" / "predict.py").write_text("v1")
    (tmp_path / "models" / "other.py").write_text("v1")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "v1")
    return tmp_path


@pytest.mark.parametrize(
    ("change", "pulled"),
    [
        (None, True),
        (("other.py", "v2"), True),
        (("my_model/predict.py", "v2"), False),
        (("my_model/new.py", "v1"), False),
    ],
)
def test_a_ci_image_is_used_only_when_built_from_the_same_model_files(monkeypatch, checkout, change, pulled) -> None:
    revision = _git(checkout, "rev-parse", "HEAD")
    if change:
        (checkout / "models" / change[0]).write_text(change[1])
    trial = _trial("dinov3_damage")
    trial.source = try_script.ModelSource(checkout, "my_model", "test")
    monkeypatch.setattr(try_script, "inspect_image", lambda reference: ("sha256:1", revision))

    expected = "ghcr.io/hotosm/fair-models/my_model@sha256:1" if pulled else None
    assert trial.published("ghcr.io/hotosm/fair-models/my_model:latest") == expected


def test_a_ci_image_from_a_commit_this_clone_lacks_is_not_used(monkeypatch, checkout) -> None:
    trial = _trial("dinov3_damage")
    trial.source = try_script.ModelSource(checkout, "my_model", "test")
    monkeypatch.setattr(try_script, "inspect_image", lambda reference: ("sha256:1", "f" * 40))

    assert trial.published("ghcr.io/hotosm/fair-models/my_model:latest") is None


@pytest.mark.parametrize(
    ("args", "published", "expected"),
    [
        ({"target": "dinov3_damage"}, "ghcr@sha256:1", "ghcr@sha256:1"),
        ({"target": "dinov3_damage"}, None, "built"),
        ({"target": "dinov3_damage", "build": True}, "ghcr@sha256:1", "built"),
        ({"target": "123", "remote": True}, "ghcr@sha256:1", "ghcr@sha256:1"),
    ],
)
def test_images_come_from_ci_when_they_match_and_are_built_otherwise(monkeypatch, args, published, expected) -> None:
    trial = _trial("dinov3_damage", **{"build": False, "remote": False, "commit": "a" * 40} | args)
    trial.images = {}
    references = []
    monkeypatch.setattr(trial, "published", lambda reference: references.append(reference) or published)
    monkeypatch.setattr(trial, "build_image", lambda target: "built")

    trial.resolve_images()

    assert set(trial.images.values()) == {expected}
    assert bool(references) != args.get("build", False)
    tag = "pr-123" if args["target"] == "123" else "latest"
    assert all(reference.endswith((f":{tag}", f":{tag}-inference")) for reference in references)


def test_remote_stops_when_the_ci_images_are_not_built_from_its_commit(monkeypatch) -> None:
    trial = _trial("dinov3_damage", target="123", remote=True, build=False, commit="a" * 40)
    trial.images = {}
    monkeypatch.setattr(trial, "published", lambda reference: None)

    with pytest.raises(try_script.StepError, match="isn't built from"):
        trial.resolve_images()


@pytest.mark.parametrize(
    "href", ["../../../secret.txt", "/etc/hostname", "link.txt", f"{try_script.REPO_RAW}../secret.txt"]
)
def test_read_href_refuses_files_outside_the_repository(tmp_path: Path, href: str) -> None:
    repo = tmp_path / "repo"
    model = repo / "models" / "my_model"
    model.mkdir(parents=True)
    (tmp_path / "secret.txt").write_text("secret")
    (model / "link.txt").symlink_to(tmp_path / "secret.txt")

    with pytest.raises(try_script.StepError, match="outside the repository"):
        try_script.read_href(href, model, repo)


def test_read_href_reads_files_inside_the_repository(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    model = repo / "models" / "my_model"
    (model / "example").mkdir(parents=True)
    (model / "example" / "labels.geojson").write_text("model")
    (repo / "README.md").write_text("repo")

    assert try_script.read_href("example/labels.geojson", model, repo) == b"model"
    assert try_script.read_href(f"{try_script.REPO_RAW}README.md", model, repo) == b"repo"


def test_remote_registration_pins_develop_links_to_the_pr_commit_and_keeps_other_links() -> None:
    trial = _trial("dinov3_damage", remote=True, commit="c" * 40, target="123", category="other")
    trial.images, trial.endpoint = {"mlm:inference": "ghcr.io/hotosm/fair-models/dinov3_damage@sha256:1"}, ""
    trial.api = FakeApi([], {"status": "active", "stac_item_id": "item", "error": ""})
    trial.register_base_model()

    hrefs = {link["href"] for link in trial.api.posted["stac_item"]["links"]}
    hrefs |= {asset["href"] for asset in trial.api.posted["stac_item"]["assets"].values()}
    assert (
        "https://raw.githubusercontent.com/hotosm/fAIr-models/" + "c" * 40 + "/models/dinov3_damage/README.md" in hrefs
    )
    assert not any("refs/heads/develop" in href for href in hrefs)
    assert any(
        href.startswith("https://huggingface.co/hotosm/") and href.endswith("xbd_splits.geojson") for href in hrefs
    )
