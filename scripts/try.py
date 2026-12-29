#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.27", "rasterio>=1.4"]
# ///
"""Put one model, base and fine-tuned, into a local fAIr try-now page run from fAIr's published images.

    just try 86                                   # a pull request
    just try dinov3_convnext_buildings            # a model in this checkout
    just try 86 --labels=area.geojson --imagery='https://.../{z}/{x}/{y}'
    just try dinov3_damage --labels=area.geojson --imagery='pre=https://...' --imagery='post=https://...'
    FAIR_TOKEN=... just try 86 --remote=<commit> --api=https://stage.ai.hotosm.org   # CI images, on a running fAIr

Without --labels it fine-tunes on the item's fair:finetune-example; --sample fine-tunes on the model's sample,
which only proves the pipeline runs.
Tested on Linux only. It runs the pull request's code with access to the Docker socket; read the diff first.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx
import rasterio

MODELS_ROOT = Path(__file__).resolve().parent.parent
CACHE = Path.home() / ".cache" / "fair-try"
FAIR_DIR = CACHE / "fair"
FAIR_RAW = "https://raw.githubusercontent.com/hotosm/fAIr"
REGISTRY = "localhost:5055"
GHCR = "ghcr.io/hotosm/fair-models"
REGISTRY_CONTAINER = "fair-try-registry"
REGISTRY_IMAGE = "registry:2.8.3"
NETWORK = "fair-net"
WORKER_LOGS = "see `docker compose -p fair logs worker`"
FINETUNE_EXAMPLE_REL = "fair:finetune-example"
# Files this repository serves once merged; a pull request adds them before they exist on develop.
REPO_RAW = "https://raw.githubusercontent.com/hotosm/fAIr-models/refs/heads/develop/"


class StepError(Exception):
    pass


def require(condition: object, message: str) -> None:
    if not condition:
        raise StepError(message)


def run(*command: str, cwd: Path | None = None) -> str:
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True)
    if result.returncode != 0:
        detail = result.stderr.strip()[-600:]
        raise StepError(f"`{' '.join(command[:4])} ...` exited {result.returncode}: {detail}")
    return result.stdout.strip()


def wait_for_http(url: str, timeout_seconds: int) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=5).status_code == 200:
                return
        except httpx.TransportError:  # the container is still starting; retry until the deadline
            pass
        time.sleep(5)
    raise StepError(f"{url} did not answer 200 within {timeout_seconds}s")


def read_env(path: Path) -> dict[str, str]:
    lines = [line.strip() for line in path.read_text().splitlines()]
    return dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))


def wants_gpu_steps(settings: dict[str, str], docker_runtimes: dict[str, object]) -> bool:
    return "nvidia" in docker_runtimes and not settings.get("PIPELINE_STEP_RUNTIME")


class FairStack:
    """fAIr's own compose file and example settings, run under the project name `fair`."""

    def __init__(self, fair_py_ops: bool = False) -> None:
        self.fair_py_ops = fair_py_ops

    def fetch(self, ref: str, env_file: Path | None) -> str:
        """Download fAIr's compose file and example settings at `ref`; return the dev token."""
        FAIR_DIR.mkdir(parents=True, exist_ok=True)
        for name in ("docker-compose.yml", "env_example"):
            response = httpx.get(f"{FAIR_RAW}/{ref}/{name}", timeout=60)
            require(response.is_success, f"HTTP {response.status_code} for fAIr {ref}/{name}")
            (FAIR_DIR / name).write_text(response.text)
        source = env_file or FAIR_DIR / "env_example"
        settings_text = source.read_text()
        runtimes = json.loads(run("docker", "info", "--format", "{{json .Runtimes}}"))
        if wants_gpu_steps(read_env(source), runtimes):
            # Compose (checked on v5.8.1) takes the last of duplicate keys in .env.
            settings_text += "\nPIPELINE_STEP_RUNTIME=nvidia\n"
        (FAIR_DIR / ".env").write_text(settings_text)
        settings = read_env(FAIR_DIR / ".env")
        require("FAIR_DEV_TOKEN" in settings, f"{source} has no FAIR_DEV_TOKEN")
        return settings["FAIR_DEV_TOKEN"]

    def compose(self, models: Path, *arguments: str) -> None:
        # The api and worker import pipelines from /opt/fair-models (fAIr backend/Dockerfile).
        mount = f"{models}:/opt/fair-models/models:ro"
        volumes = [mount]
        if self.fair_py_ops:
            volumes.append(f"{MODELS_ROOT / 'fair'}:/opt/fair-models/fair:ro")
        services: dict[str, dict] = {name: {"volumes": volumes} for name in ("api", "worker")}
        # The published frontend image disables sign-in on try-now; runtime config overrides it.
        services["frontend-assets"] = {"environment": {"VITE_DISABLE_AUTH_ON_TRY_FAIR": "false"}}
        # Browsers resolve *.localhost to the host (RFC 6761), so MinIO and API links load there and in compose.
        settings = read_env(FAIR_DIR / ".env")
        if settings.get("AWS_ENDPOINT_URL") == "http://minio:9000":
            services["minio"] = {"networks": {"default": {"aliases": ["minio.localhost"]}}}
            for name in ("api", "worker"):
                services[name]["environment"] = {"AWS_ENDPOINT_URL": "http://minio.localhost:9000"}
        if settings.get("API_BASE_URL") == "http://api:8000/api/v1":
            services["api"]["networks"] = {"default": {"aliases": ["api.localhost"]}}
            for name in ("api", "worker"):
                services[name].setdefault("environment", {})["API_BASE_URL"] = "http://api.localhost:8000/api/v1"
        override = FAIR_DIR / "compose.models.json"
        override.write_text(json.dumps({"services": services}))
        run(
            "docker", "compose", "-p", "fair", "-f", "docker-compose.yml", "-f", str(override), *arguments, cwd=FAIR_DIR
        )


class FairApi:
    def __init__(self, base_url: str, token: str, survives_restarts: bool = False) -> None:
        self.base_url = base_url.rstrip("/")
        self.survives_restarts = survives_restarts
        self.http = httpx.Client(
            base_url=f"{self.base_url}/api/v1",
            headers={"Authorization": f"Bearer {token}"},
            timeout=120.0,
        )

    def get(self, path: str) -> Any:
        return self._json(self.http.get(path))

    def post(self, path: str, payload: dict | None = None, **kwargs: Any) -> Any:
        return self._json(self.http.post(path, json=payload, **kwargs))

    def wait(self, path: str, finished: set[str], timeout_seconds: int) -> dict:
        deadline = time.monotonic() + timeout_seconds
        while (record := self.poll(path) if self.survives_restarts else self.get(path))["status"] not in finished:
            require(time.monotonic() < deadline, f"{path} still {record['status']}")
            time.sleep(10)
        return record

    def poll(self, path: str) -> dict:
        try:
            response = self.http.get(path)
        except httpx.TransportError:  # the server restarts; keep polling until the deadline
            return {"status": "unreachable"}
        # A shared fAIr answers 5xx while another change restarts its backend.
        if response.status_code >= 500:
            return {"status": f"HTTP {response.status_code}"}
        return self._json(response)

    @staticmethod
    def _json(response: httpx.Response) -> Any:
        if response.is_error:
            raise StepError(f"HTTP {response.status_code} {response.url}: {response.text[:300]}")
        return response.json()


@dataclass(frozen=True)
class ModelSource:
    root: Path
    name: str
    origin: str

    @property
    def directory(self) -> Path:
        return self.root / "models" / self.name

    @property
    def item(self) -> dict:
        return json.loads((self.directory / "stac-item.json").read_text())

    @classmethod
    def from_pull_request(cls, number: str, models_dir: Path, model: str | None) -> "ModelSource":
        branch = f"fair-try-pr-{number}"
        worktree = CACHE / f"pr-{number}"
        run(
            "git",
            "-C",
            str(models_dir),
            "fetch",
            "--quiet",
            "https://github.com/hotosm/fAIr-models.git",
            f"+pull/{number}/head:{branch}",
            "+develop:refs/fair-try/develop",
        )
        run("git", "-C", str(models_dir), "worktree", "prune")
        if worktree.exists():
            run("git", "-C", str(worktree), "checkout", "--quiet", "--detach", branch)
        else:
            run(
                "git",
                "-C",
                str(models_dir),
                "worktree",
                "add",
                "--quiet",
                "--detach",
                str(worktree),
                branch,
            )
        changed = run(
            "git",
            "-C",
            str(worktree),
            "diff",
            "--name-only",
            "refs/fair-try/develop...HEAD",
            "--",
            "models/",
        )
        names = {path.split("/")[1] for path in changed.splitlines() if path.count("/") >= 2}
        models = sorted(n for n in names if (worktree / "models" / n / "stac-item.json").exists())
        if model:
            require((worktree / "models" / model / "stac-item.json").exists(), f"no models/{model}")
            models = [model]
        require(
            len(models) == 1,
            f"PR {number} changes models {models or 'none'}; pick one with --model",
        )
        return cls(worktree, models[0], f"PR #{number}")

    @classmethod
    def from_checkout(cls, name: str, models_dir: Path) -> "ModelSource":
        require(
            (models_dir / "models" / name / "stac-item.json").exists(),
            f"no models/{name} in {models_dir}",
        )
        return cls(models_dir, name, f"{models_dir.name} checkout")


INPUT_PREFIX = re.compile(r"([a-z0-9_-]+)=(.+)")


def imagery_by_input(values: list[str], input_names: list[str]) -> dict[str, str]:
    """Each `--imagery` value as `{input name: TMS URL}`: a bare URL for a one-input model, else `name=URL` each."""
    if len(values) == 1 and not INPUT_PREFIX.fullmatch(values[0]):
        require(len(input_names) == 1, f"the model takes {input_names}; give --imagery name=URL for each")
        return {input_names[0]: values[0]}
    named = {}
    for value in values:
        match = INPUT_PREFIX.fullmatch(value)
        if match is None:
            raise StepError(f"--imagery {value!r} needs the form name=URL when the model takes {input_names}")
        named[match[1]] = match[2]
    require(
        len(named) == len(values) and set(named) == set(input_names),
        f"--imagery names {sorted(named)} must be the model inputs {input_names}, each once",
    )
    return {name: named[name] for name in input_names}


def read_features(labels: Path) -> list[dict]:
    require(labels.is_file(), f"no labels file {labels}")
    features = json.loads(labels.read_text())["features"]
    require(features, f"{labels} holds no features")
    require(all(f["geometry"] for f in features), f"{labels} has features without geometry")
    return features


def coordinates(geometry: Any) -> Iterator[tuple[float, float]]:
    if isinstance(geometry[0], int | float):
        yield geometry[0], geometry[1]
    else:
        for part in geometry:
            yield from coordinates(part)


@dataclass(frozen=True)
class TrainingData:
    labels: Path
    bounds: tuple[float, float, float, float]
    geometry_types: list[str]
    imagery: dict[str, str]
    zoom: int
    class_property: str | None
    origin: str
    class_map: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_sample(cls, model_directory: Path, input_names: list[str]) -> "TrainingData":
        sample = model_directory / "sample"
        item = json.loads((sample / "stac-item.json").read_text())
        properties = item["properties"]
        chips = next(asset["href"] for asset in item["assets"].values() if "data" in asset["roles"])
        # The zoom the sample was built at, read back as fair.sample does: one COG block per chip.
        with rasterio.open(sample / chips) as cog:
            require(cog.crs == "EPSG:3857", f"{sample / chips} is in {cog.crs}; a packed sample is in EPSG:3857")
            zoom = round(math.log2(2 * math.pi * 6378137 / (cog.res[0] * cog.block_shapes[0][0])))
        sources = {link.get("title"): link["href"] for link in item["links"] if link["rel"] == "source"}
        if all(f"Imagery for input {name}" in sources for name in input_names):
            imagery = {name: sources[f"Imagery for input {name}"] for name in input_names}
        else:
            require(
                len(input_names) == 1 and "fair:source_imagery" in properties,
                f"{sample} declares no imagery; pass --labels and --imagery",
            )
            imagery = {input_names[0]: properties["fair:source_imagery"]}
        west, south, east, north = item["bbox"]
        return cls(
            labels=sample / item["assets"]["labels"]["href"],
            bounds=(west, south, east, north),
            geometry_types=[k for k in properties["keywords"] if k in ("point", "line", "polygon")],
            imagery=imagery,
            zoom=zoom,
            class_property=",".join(properties["label:properties"]),
            origin="the model's sample",
        )

    @classmethod
    def from_labels(
        cls, labels: Path, imagery: dict[str, str], zoom: int, class_property: str | None
    ) -> "TrainingData":
        features = read_features(labels)
        points = [p for f in features for p in coordinates(f["geometry"]["coordinates"])]
        longitudes, latitudes = zip(*points, strict=True)
        kinds = {f["geometry"]["type"].removeprefix("Multi").replace("LineString", "Line").lower() for f in features}
        return cls(
            labels=labels,
            bounds=(min(longitudes), min(latitudes), max(longitudes), max(latitudes)),
            geometry_types=sorted(kinds),
            imagery=imagery,
            zoom=zoom,
            class_property=class_property,
            origin=f"{labels}",
        )

    @classmethod
    def from_example(cls, model_directory: Path, link: dict, input_names: list[str]) -> "TrainingData":
        repo = model_directory.parent.parent
        example = json.loads(read_href(link["href"], model_directory, repo))
        xyz = [source for source in example["links"] if source["rel"] == "xyz"]
        if len(input_names) == 1:
            require(len(xyz) == 1, "the fine-tune example needs one xyz link to its imagery")
            imagery = {input_names[0]: xyz[0]["href"]}
        else:
            titled = {source.get("title"): source["href"] for source in xyz}
            missing = [name for name in input_names if name not in titled]
            require(not missing, f"the fine-tune example lacks an xyz link for input {missing}")
            imagery = {name: titled[name] for name in input_names}
        labels = CACHE / "examples" / f"{example['id']}.geojson"
        labels.parent.mkdir(parents=True, exist_ok=True)
        labels.write_bytes(read_href(example["assets"]["labels"]["href"], model_directory, repo))
        properties = example["properties"]
        class_property = ",".join(properties["label:properties"]) if properties.get("label:properties") else None
        data = cls.from_labels(labels, imagery, properties["dataset:zoom"], class_property)
        return replace(data, origin=f"the fine-tune example {example['id']}", class_map=link.get("fair:class_map", {}))


def read_href(href: str, model_directory: Path, repo: Path) -> bytes:
    """A file this checkout holds (relative to the model, or a develop URL into this repository) or a download."""
    if href.startswith(("http://", "https://")) and not href.startswith(REPO_RAW):
        response = httpx.get(href, follow_redirects=True, timeout=120)
        require(response.status_code == 200, f"{href} returned HTTP {response.status_code}")
        return response.content
    path = repo / href.removeprefix(REPO_RAW) if href.startswith(REPO_RAW) else model_directory / href
    require(path.resolve().is_relative_to(repo.resolve()), f"{href} points outside the repository")
    return path.read_bytes()


class Trial:
    """One model taken from source to a base and a fine-tuned model in the local fAIr."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.stack = FairStack(args.fair_py_ops)
        self.api: FairApi
        self.token = ""
        self.args = args
        self.source: ModelSource
        self.images: dict[str, str] = {}
        self.endpoint = ""
        self.category = ""
        self.base_model_id = ""
        self.dataset_id = ""
        self.class_map: dict[str, str] = {}
        self.training_id = 0
        self.local_model_id = ""
        self.local_model_title = ""

    def steps(self) -> list[tuple[str, Callable[[], str]]]:
        if self.args.remote:
            return [
                ("resolve model", self.resolve_model),
                ("wait for the PR's code on fAIr", self.connect),
                ("resolve images", self.pull_request_images),
                ("register base model", self.register_base_model),
                ("build dataset", self.trainable(self.build_dataset)),
                ("fine-tune", self.trainable(self.fine_tune)),
                ("publish local model", self.trainable(self.publish)),
                ("compare scores", self.trainable(self.scores)),
            ]
        return [
            ("resolve model", self.resolve_model),
            ("start fAIr", self.start_stack),
            ("build images", self.build_images),
            ("serve model", self.serve_model),
            ("register base model", self.register_base_model),
            ("build dataset", self.build_dataset),
            ("fine-tune", self.fine_tune),
            ("publish local model", self.publish),
        ]

    def resolve_model(self) -> str:
        if self.args.target.isdigit():
            self.source = ModelSource.from_pull_request(self.args.target, MODELS_ROOT, self.args.model)
        else:
            self.source = ModelSource.from_checkout(self.args.target, MODELS_ROOT)
        return f"{self.source.name} from {self.source.origin} ({self.source.root})"

    def trainable(self, step: Callable[[], str]) -> Callable[[], str]:
        def run_if_trainable() -> str:
            if "mlm:training" not in self.source.item["assets"]:
                return f"skipped: {self.source.name} has no mlm:training"
            return step()

        return run_if_trainable

    def connect(self) -> str:
        """Wait until the fAIr at --api has loaded this PR's commit (fAIr's chart, backend.previewModels)."""
        self.api = FairApi(self.args.api, os.environ["FAIR_TOKEN"], survives_restarts=True)
        commit = run("git", "-C", str(self.source.root), "rev-parse", "HEAD")
        require(
            commit == self.args.commit,
            f"PR {self.args.target} moved to {commit} after CI built {self.args.commit}; label it again",
        )
        # ArgoCD polls Git every 3 minutes, then the backend pod restarts.
        deadline = time.monotonic() + 1800
        while not self.has_loaded(commit):
            require(time.monotonic() < deadline, f"{self.api.base_url} hasn't loaded {commit}")
            time.sleep(30)
        return f"{self.api.base_url} runs {commit}"

    def has_loaded(self, commit: str) -> bool:
        try:
            response = httpx.get(f"{self.api.base_url}/api/", timeout=30)
        except httpx.TransportError:  # the backend restarts; keep waiting until the deadline
            return False
        # The ingress answers 5xx while the backend pod restarts.
        return response.is_success and commit in response.json().get("fair_models_revisions", [])

    def pull_request_images(self) -> str:
        for asset, suffix in (("mlm:training", ""), ("mlm:inference", "-inference")):
            if asset not in self.source.item["assets"]:
                continue
            repository = f"{GHCR}/{self.source.name}"
            reference = f"{repository}:pr-{self.args.target}{suffix}"
            digest = run("docker", "buildx", "imagetools", "inspect", reference, "--format", "{{.Manifest.Digest}}")
            self.images[asset] = f"{repository}@{digest}"
        return ", ".join(self.images.values())

    def start_stack(self) -> str:
        self.token = self.stack.fetch(self.args.fair_ref, self.args.env_file)
        self.api = FairApi(self.args.api, self.token)
        models = self.source.root / "models"
        self.stack.compose(models, "pull", "--quiet")
        self.stack.compose(models, "up", "-d", "--no-build")
        # Both cache imported pipeline modules, so a new push to the same PR needs a restart.
        self.stack.compose(models, "restart", "api", "worker")
        wait_for_http(f"{self.api.base_url}/api/v1/health/", timeout_seconds=600)
        health = self.api.get("/health/")
        down = [name for name in ("postgresql", "s3", "stac_api", "zenml") if not health[name]]
        require(not down, f"stack services down: {down}")
        return f"fAIr up at {self.api.base_url}"

    def ensure_registry(self) -> None:
        if not run("docker", "ps", "--filter", f"name=^{REGISTRY_CONTAINER}$", "--format", "{{.Names}}"):
            run("docker", "rm", "-f", REGISTRY_CONTAINER)
            run(
                "docker",
                "run",
                "-d",
                "--name",
                REGISTRY_CONTAINER,
                "--restart",
                "unless-stopped",
                "-p",
                "127.0.0.1:5055:5000",
                REGISTRY_IMAGE,
            )

    def build_images(self) -> str:
        self.ensure_registry()
        dockerfile = str(self.source.directory / "Dockerfile")
        for asset, target in (("mlm:training", "runtime"), ("mlm:inference", "inference")):
            if asset not in self.source.item["assets"]:
                continue
            reference = f"{REGISTRY}/fair-try/{self.source.name}:{target}"
            if not self.args.skip_build:
                # Host networking uses the host resolver; some routers refuse DNS from the bridge.
                run(
                    "docker",
                    "build",
                    "-q",
                    "--network",
                    "host",
                    "-f",
                    dockerfile,
                    "--target",
                    target,
                    "-t",
                    reference,
                    str(self.source.root),
                )
                run("docker", "push", "-q", reference)
            digests = run("docker", "inspect", "--format", "{{range .RepoDigests}}{{println .}}{{end}}", reference)
            self.images[asset] = next(d for d in digests.split() if d.startswith(f"{REGISTRY}/"))
        return ", ".join(self.images.values())

    def serve_model(self) -> str:
        require("mlm:inference" in self.images, f"{self.source.name} has no mlm:inference image to serve")
        container = f"fair-try-{self.source.name.replace('_', '-')}"
        gateway = run(
            "docker",
            "network",
            "inspect",
            NETWORK,
            "--format",
            "{{(index .IPAM.Config 0).Gateway}}",
        )
        run("docker", "rm", "-f", container)
        run(
            "docker",
            "run",
            "-d",
            "--name",
            container,
            "--network",
            NETWORK,
            "-p",
            f"{gateway}::8080",
            "-e",
            f"MODEL_MODULE=models.{self.source.name}.predict",
            self.images["mlm:inference"],
            "fair.serve.base:create_app",
            "--factory",
            "--host",
            "0.0.0.0",
            "--port",
            "8080",
        )
        port = run("docker", "port", container, "8080/tcp").splitlines()[0].rsplit(":", 1)[1]
        wait_for_http(f"http://{gateway}:{port}/health", timeout_seconds=300)
        self.endpoint = f"http://{gateway}:{port}/predict"
        return f"{container} serving {self.endpoint}"

    def register_base_model(self) -> str:
        item = self.source.item
        for asset, reference in self.images.items():
            item["assets"][asset]["href"] = reference
        if self.args.remote:
            item["id"] += f"-pr-{self.args.target}"
            item["properties"]["mlm:name"] += f"-pr-{self.args.target}"
        self.category = self.args.category or self.guess_category(item["properties"]["keywords"])
        payload = {"stac_item": item, "category": self.category}
        if self.endpoint:
            payload["inference_endpoint"] = self.endpoint
        created = self.api.post("/base-models/", payload)
        model = self.api.wait(f"/base-models/{created['id']}/", {"active", "failed"}, 3600)
        require(model["status"] == "active", f"registration failed: {model['error'] or WORKER_LOGS}")
        self.base_model_id = model["stac_item_id"]
        return f"base model {self.base_model_id} active (category {self.category})"

    def guess_category(self, keywords: list[str]) -> str:
        slugs = [category["slug"] for category in self.api.get("/categories/")["results"]]
        matches = [s for k in keywords for s in slugs if s.rstrip("s") == k.rstrip("s")]
        require(matches or self.args.remote, f"no category matches keywords {keywords}; pass --category")
        return matches[0] if matches else "other"

    def training_data(self) -> TrainingData:
        properties = self.source.item["properties"]
        input_names = [model_input["name"] for model_input in properties["mlm:input"]]
        zoom = self.args.zoom or properties["fair:preview"]["zoom"]["recommended"]
        if self.args.labels:
            return TrainingData.from_labels(
                self.args.labels, imagery_by_input(self.args.imagery, input_names), zoom, self.args.class_property
            )
        if self.args.sample:
            return TrainingData.from_sample(self.source.directory, input_names)
        example = next((link for link in self.source.item["links"] if link["rel"] == FINETUNE_EXAMPLE_REL), None)
        if example is None:
            raise StepError(f"{self.source.name} doesn't link a {FINETUNE_EXAMPLE_REL}; pass --sample or --labels")
        return TrainingData.from_example(self.source.directory, example, input_names)

    def create_aoi(self, bounds: tuple[float, float, float, float]) -> int:
        west, south, east, north = bounds
        ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
        aoi = self.api.post(
            "/aois/",
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {"dataset": None},
            },
        )
        return aoi["properties"]["id"]

    def build_dataset(self) -> str:
        data = self.training_data()
        aoi_id = self.create_aoi(data.bounds)
        properties = self.source.item["properties"]
        fields = {
            "title": f"try-{self.source.name}-{int(time.time())}",
            "description": f"just try {self.source.name} ({self.source.origin})",
            "imagery": json.dumps(data.imagery),
            "category": self.category,
            "zoom": str(data.zoom),
            "aoi_ids": json.dumps([aoi_id]),
            "label_tasks": json.dumps(properties["mlm:tasks"][:1]),
            "keywords": json.dumps(properties["keywords"]),
            "label_type": "vector",
            "geometry_types": json.dumps(data.geometry_types),
        }
        if data.class_property:
            fields["class_property"] = data.class_property
        labels = {"labels_file": (data.labels.name, data.labels.read_bytes(), "application/octet-stream")}
        created = self.api.post("/datasets/build/", data=fields, files=labels)
        dataset = self.api.wait(f"/datasets/{created['id']}/", {"built", "failed"}, 1800)
        require(dataset["status"] == "built", f"dataset build failed: {dataset['error'] or WORKER_LOGS}")
        self.dataset_id = created["stac_id"]
        self.class_map = data.class_map
        return f"dataset {self.dataset_id} from {data.origin} at zoom {data.zoom}"

    def fine_tune(self) -> str:
        payload: dict[str, Any] = {
            "base_model_stac_id": self.base_model_id,
            "dataset_stac_id": self.dataset_id,
            "model_name": f"try-{self.source.name.replace('_', '-')}-{int(time.time())}",
        }
        if self.args.overrides:
            payload["overrides"] = self.args.overrides
        if self.class_map:
            payload["class_map"] = self.class_map
        created = self.api.post("/trainings/submit/", payload)
        training = self.api.wait(
            f"/trainings/{created['id']}/",
            {"completed", "failed", "cancelled"},
            self.args.train_timeout,
        )
        require(training["status"] == "completed", f"training {training['status']}: {WORKER_LOGS}")
        self.training_id = created["id"]
        return f"training {self.training_id} completed"

    def publish(self) -> str:
        self.local_model_title = f"try-{self.source.name}-training-{self.training_id}"
        published = self.api.post(
            f"/trainings/{self.training_id}/publish/",
            {
                "title": self.local_model_title,
                "description": f"just try {self.source.name}",
            },
        )
        self.local_model_id = published["local_model_stac_id"]
        return f"local model {self.local_model_id} ({self.local_model_title})"

    def scores(self) -> str:
        found = self.api.get(f"/local-models/?stac_item_id={self.local_model_id}&expand=stac")["results"]
        require(found, f"{self.local_model_id} isn't listed on {self.api.base_url}")
        properties = found[0]["stac"]["properties"]
        tuned, base = properties.get("fair:metrics"), properties.get("fair:baseline_metrics")
        require(tuned and base, f"{self.local_model_id} lacks fair:metrics or fair:baseline_metrics")
        return "\n    ".join(f"{name}: base {base.get(name)}, fine-tuned {value}" for name, value in tuned.items())


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", help="fAIr-models PR number, or a model folder under models/")
    parser.add_argument("--model", help="model folder, when the PR changes more than one")
    parser.add_argument(
        "--labels", type=Path, help="GeoJSON labels to fine-tune on; default: the item's fair:finetune-example"
    )
    parser.add_argument(
        "--sample", action="store_true", help="fine-tune on the sample, which only proves the pipeline runs"
    )
    parser.add_argument(
        "--imagery",
        action="append",
        help="TMS URL with {z}/{x}/{y} for --labels; for a model with several inputs, name=URL once per input",
    )
    parser.add_argument(
        "--class-property", help="class property in --labels, comma-separated for several; default: class"
    )
    parser.add_argument("--zoom", type=int, help="zoom for --labels; default: fair:preview")
    parser.add_argument("--category", help="category slug; default: matched from item keywords")
    parser.add_argument(
        "--overrides",
        type=json.loads,
        help="training hyperparameters as JSON, e.g. '{\"epochs\": 2}'",
    )
    parser.add_argument("--skip-build", action="store_true", help="reuse images from the last run")
    parser.add_argument(
        "--fair-py-ops", action="store_true", help="run fAIr's api and worker on this checkout's fair package"
    )
    parser.add_argument("--train-timeout", type=int, default=7200, help="seconds to wait for training")
    parser.add_argument("--fair-ref", default="develop", help="fAIr branch or tag for the compose file")
    parser.add_argument("--env-file", type=Path, help="fAIr settings; default: fAIr's env_example")
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument(
        "--remote",
        metavar="COMMIT",
        dest="commit",
        help="register the PR's CI images (pr-<N>), built from COMMIT, as <name>-pr-<N> on the fAIr at --api, "
        "signed in with FAIR_TOKEN",
    )
    args = parser.parse_args()
    args.remote = args.commit is not None
    if args.remote and not (args.target.isdigit() and os.environ.get("FAIR_TOKEN")):
        parser.error("--remote needs a PR number and FAIR_TOKEN")
    if bool(args.labels) != bool(args.imagery):
        parser.error("--labels and --imagery go together")
    if not args.labels and (args.zoom or args.class_property):
        parser.error("--zoom and --class-property apply only with --labels")
    if args.sample and args.labels:
        parser.error("--sample and --labels exclude each other")
    if args.model and not args.target.isdigit():
        parser.error("--model applies only to a PR number")
    if args.labels and not args.labels.is_file():
        parser.error(f"no labels file {args.labels}")
    return args


def main() -> int:
    args = parse_arguments()
    trial = Trial(args)
    steps = trial.steps()
    for number, (name, step) in enumerate(steps, start=1):
        label = f"[{number}/{len(steps)}] {name}"
        print(f"{label} ...", flush=True)
        started = time.monotonic()
        try:
            detail = step()
        except (StepError, httpx.TransportError) as failure:
            print(f"{label} FAILED after {time.monotonic() - started:.0f}s\n    {failure}")
            return 1
        print(f"{label} ok ({time.monotonic() - started:.0f}s)\n    {detail}", flush=True)
    print(f"\nOpen {args.api}/try-fair, switch to Advanced mode and pick\n  base model  {trial.base_model_id}")
    if trial.local_model_title:
        print(f"  fine-tuned  {trial.local_model_title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
