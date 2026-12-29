"""Tests for the Starlette serving app and ONNX session loader."""

import asyncio
import importlib
import itertools
import json
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

VALID_REQUEST = {
    "model_uri": "s3://bucket/model.onnx",
    "imagery": {"image": "https://tiles.example.com/{z}/{x}/{y}.png"},
    "bbox": [85.5, 27.6, 85.52, 27.63],
    "zoom": 18,
    "params": {"confidence_threshold": 0.5},
}


@pytest.fixture(autouse=True)
def _empty_result_cache() -> None:
    from fair.serve import base as serve_base

    serve_base._RESULT_CACHE.clear()


def _write_stub_pipeline(tmp_path: Path, module_name: str, return_payload: dict[str, Any]) -> None:
    module_dir = tmp_path
    for part in module_name.split(".")[:-1]:
        module_dir = module_dir / part
        module_dir.mkdir(exist_ok=True)
        (module_dir / "__init__.py").write_text("")
    final = module_dir / f"{module_name.rsplit('.', 1)[-1]}.py"
    final.write_text(
        textwrap.dedent(
            f"""
            def predict(session, input_images, params):
                return {return_payload!r}
            """
        )
    )


def _patch_fetch_chips(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
    from fair.serve import base as serve_base

    chips_calls: list[dict[str, Any]] = []

    async def fake_fetch_chips(imagery: dict[str, str], bbox: list[float], zoom: int, out_dir: str) -> dict[str, str]:
        chips_calls.append({"imagery": imagery, "bbox": bbox, "zoom": zoom, "out_dir": out_dir})
        chips_dirs = {name: Path(out_dir) / name for name in imagery}
        for chips_dir in chips_dirs.values():
            chips_dir.mkdir()
            (chips_dir / "OAM-1-1-18.tif").touch()
        return {name: str(chips_dir) for name, chips_dir in chips_dirs.items()}

    monkeypatch.setattr(serve_base, "_fetch_chips", fake_fetch_chips)
    return chips_calls


def test_load_session_is_cached(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fair.serve import base as serve_base

    serve_base.load_session.cache_clear()
    calls: list[str] = []

    class FakeSession:
        def __init__(self, path: str) -> None:
            calls.append(path)

    monkeypatch.setattr(serve_base, "__name__", "fair.serve.base")

    fake_model = tmp_path / "model.onnx"
    fake_model.write_bytes(b"onnx")

    import onnxruntime

    monkeypatch.setattr(
        onnxruntime, "InferenceSession", lambda path, sess_options=None, providers=None: FakeSession(path)
    )

    serve_base.load_session(str(fake_model))
    serve_base.load_session(str(fake_model))
    assert len(calls) == 1
    serve_base.load_session.cache_clear()


@pytest.mark.parametrize(("env_threads", "expected"), [(None, 2), ("0", 2), ("3", 3)])
def test_load_session_caps_threads_at_the_cgroup_quota_unless_the_env_sets_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, env_threads: str | None, expected: int
) -> None:
    from fair.serve import base as serve_base

    serve_base.load_session.cache_clear()
    threads: list[int] = []
    if env_threads is None:
        monkeypatch.delenv("FAIR_KNATIVE_ONNX_THREADS", raising=False)
    else:
        monkeypatch.setenv("FAIR_KNATIVE_ONNX_THREADS", env_threads)
    monkeypatch.setattr(serve_base, "_cgroup_cpu_count", lambda: 2)
    fake_model = tmp_path / "model.onnx"
    fake_model.write_bytes(b"onnx")

    import onnxruntime

    monkeypatch.setattr(
        onnxruntime,
        "InferenceSession",
        lambda path, sess_options, providers: threads.append(sess_options.intra_op_num_threads),
    )

    serve_base.load_session(str(fake_model))
    serve_base.load_session.cache_clear()
    assert threads == [expected]


def test_health_and_predict_routes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from starlette.testclient import TestClient

    module_name = "stubmodel.pipeline"
    stub_root = tmp_path / "stubsrc"
    stub_root.mkdir()
    _write_stub_pipeline(stub_root, module_name, {"type": "FeatureCollection", "features": []})
    sys.path.insert(0, str(stub_root))

    try:
        monkeypatch.setenv("MODEL_MODULE", module_name)
        from fair.serve import base as serve_base

        serve_base.load_session.cache_clear()

        fake_model = tmp_path / "model.onnx"
        fake_model.write_bytes(b"onnx")

        class FakeSession:
            pass

        import onnxruntime

        monkeypatch.setattr(
            onnxruntime,
            "InferenceSession",
            lambda path, sess_options=None, providers=None: FakeSession(),
        )

        chips_calls = _patch_fetch_chips(monkeypatch, tmp_path)

        importlib.invalidate_caches()
        app = serve_base.create_app()
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok"}

            request = {**VALID_REQUEST, "model_uri": str(fake_model)}
            resp = client.post("/predict", json=request)
            assert resp.status_code == 200, resp.text
            assert resp.json() == {"type": "FeatureCollection", "features": []}

            assert len(chips_calls) == 1
            assert chips_calls[0]["imagery"] == request["imagery"]
            assert chips_calls[0]["bbox"] == request["bbox"]
            assert chips_calls[0]["zoom"] == request["zoom"]
    finally:
        sys.path.remove(str(stub_root))
        serve_base.load_session.cache_clear()


def test_predict_forwards_bbox_when_pipeline_accepts_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from starlette.testclient import TestClient

    module_name = "bboxmodel.pipeline"
    stub_root = tmp_path / "stubsrc_bbox"
    package_dir = stub_root / "bboxmodel"
    package_dir.mkdir(parents=True)
    (package_dir / "__init__.py").write_text("")
    (package_dir / "pipeline.py").write_text(
        textwrap.dedent(
            """
            def predict(session, input_images, params, bbox=None):
                return {"type": "FeatureCollection", "features": [], "echo_bbox": bbox}
            """
        )
    )
    sys.path.insert(0, str(stub_root))

    try:
        monkeypatch.setenv("MODEL_MODULE", module_name)
        from fair.serve import base as serve_base

        serve_base.load_session.cache_clear()

        fake_model = tmp_path / "model.onnx"
        fake_model.write_bytes(b"onnx")

        class FakeSession:
            pass

        import onnxruntime

        monkeypatch.setattr(
            onnxruntime,
            "InferenceSession",
            lambda path, sess_options=None, providers=None: FakeSession(),
        )
        _patch_fetch_chips(monkeypatch, tmp_path)

        importlib.invalidate_caches()
        app = serve_base.create_app()
        with TestClient(app) as client:
            request = {**VALID_REQUEST, "model_uri": str(fake_model)}
            resp = client.post("/predict", json=request)
            assert resp.status_code == 200, resp.text
            assert resp.json()["echo_bbox"] == VALID_REQUEST["bbox"]
    finally:
        sys.path.remove(str(stub_root))
        serve_base.load_session.cache_clear()


@pytest.mark.parametrize("zoom", [23, 24])
def test_validate_request_accepts_zoom_up_to_24(zoom: int) -> None:
    from fair.serve.base import _validate_request

    parsed, error = _validate_request({**VALID_REQUEST, "zoom": zoom})

    assert error is None
    assert parsed is not None
    assert parsed["zoom"] == zoom


@pytest.mark.parametrize(
    ("mutation", "expected_fragment"),
    [
        ({"model_uri": ""}, "model_uri"),
        ({"imagery": {"image": ""}}, "imagery"),
        ({"imagery": {}}, "non-empty"),
        ({"imagery": {"Post image": "https://tiles.example.com/{z}/{x}/{y}.png"}}, "input name"),
        ({"image_uri": "https://tiles.example.com/{z}/{x}/{y}.png"}, "exactly one"),
        ({"bbox": [1.0, 2.0, 3.0]}, "bbox"),
        ({"bbox": [5.0, 5.0, 1.0, 1.0]}, "west<east"),
        ({"bbox": ["a", "b", "c", "d"]}, "numbers"),
        ({"zoom": "high"}, "zoom"),
        ({"zoom": 99}, "zoom"),
        ({"zoom": 25}, "zoom"),
        ({"params": [1, 2]}, "params"),
    ],
)
def test_predict_rejects_invalid_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutation: dict[str, Any],
    expected_fragment: str,
) -> None:
    from starlette.testclient import TestClient

    module_name = "stubmodel_invalid.pipeline"
    stub_root = tmp_path / "stubsrc"
    stub_root.mkdir(exist_ok=True)
    _write_stub_pipeline(stub_root, module_name, {"type": "FeatureCollection", "features": []})
    sys.path.insert(0, str(stub_root))

    try:
        monkeypatch.setenv("MODEL_MODULE", module_name)
        from fair.serve import base as serve_base

        app = serve_base.create_app()
        with TestClient(app) as client:
            resp = client.post("/predict", json={**VALID_REQUEST, **mutation})
            assert resp.status_code == 400
            assert expected_fragment in resp.json()["error"]
    finally:
        sys.path.remove(str(stub_root))


def test_predict_rejects_missing_required_field(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from starlette.testclient import TestClient

    module_name = "stubmodel_missing.pipeline"
    stub_root = tmp_path / "stubsrc"
    stub_root.mkdir()
    _write_stub_pipeline(stub_root, module_name, {"type": "FeatureCollection", "features": []})
    sys.path.insert(0, str(stub_root))

    try:
        monkeypatch.setenv("MODEL_MODULE", module_name)
        from fair.serve import base as serve_base

        app = serve_base.create_app()
        with TestClient(app) as client:
            resp = client.post("/predict", json={"image_uri": "x"})
            assert resp.status_code == 400
    finally:
        sys.path.remove(str(stub_root))


def test_create_app_requires_model_module(monkeypatch: pytest.MonkeyPatch) -> None:
    from fair.serve.base import ServeConfigError, create_app

    monkeypatch.delenv("MODEL_MODULE", raising=False)
    with pytest.raises(ServeConfigError):
        create_app()


def test_create_app_requires_predict_function(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    module_root = tmp_path / "badsrc"
    module_root.mkdir()
    package_dir = module_root / "badmodel"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("")
    (package_dir / "pipeline.py").write_text("VALUE = 1\n")
    sys.path.insert(0, str(module_root))

    try:
        monkeypatch.setenv("MODEL_MODULE", "badmodel.pipeline")
        from fair.serve.base import ServeConfigError, create_app

        with pytest.raises(ServeConfigError):
            create_app()
    finally:
        sys.path.remove(str(module_root))


def test_predict_handles_invalid_json_and_pipeline_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from starlette.testclient import TestClient

    stub_root = tmp_path / "stubsrc3"
    stub_root.mkdir()
    _write_stub_pipeline(stub_root, "errormodel.pipeline", {"unused": True})
    sys.path.insert(0, str(stub_root))

    try:
        monkeypatch.setenv("MODEL_MODULE", "errormodel.pipeline")
        from fair.serve import base as serve_base

        def _raise_error(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("boom")

        app = serve_base.create_app()
        with TestClient(app) as client:
            bad_json = client.post(
                "/predict",
                content="{not-json}",
                headers={"content-type": "application/json"},
            )
            assert bad_json.status_code == 400

            serve_base.load_session.cache_clear()
            monkeypatch.setattr(serve_base, "load_session", _raise_error)

            failed = client.post("/predict", json=VALID_REQUEST)
            assert failed.status_code == 500
            assert failed.json()["error"] == "boom"
    finally:
        sys.path.remove(str(stub_root))


def _request(*, client_disconnects: bool, body: dict[str, Any] = VALID_REQUEST) -> Any:
    """Starlette request whose receive reports a disconnect or blocks like a live client."""
    from starlette.requests import Request

    body_sent = False

    async def receive() -> dict[str, Any]:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        if client_disconnects:
            return {"type": "http.disconnect"}
        await asyncio.Event().wait()
        return {}

    return Request({"type": "http", "method": "POST", "headers": []}, receive)


class _RecordingPipeline:
    def __init__(self) -> None:
        self.calls = 0

        self.input_images: dict[str, str] = {}

    def predict(self, session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        self.input_images = input_images
        return {"type": "FeatureCollection", "features": []}


def test_disconnect_during_chip_download_cancels_it_and_skips_predict(monkeypatch: pytest.MonkeyPatch) -> None:
    from fair.serve import base as serve_base

    download = {"started": False, "finished": False}

    async def slow_fetch_chips(imagery: dict[str, str], bbox: list[float], zoom: int, out_dir: str) -> dict[str, str]:
        download["started"] = True
        await asyncio.sleep(30)
        download["finished"] = True
        return {name: out_dir for name in imagery}

    monkeypatch.setattr(serve_base, "_fetch_chips", slow_fetch_chips)
    monkeypatch.setattr(serve_base, "load_session", lambda model_uri: object())
    monkeypatch.setattr(serve_base, "_DISCONNECT_POLL_SECONDS", 0.01)
    pipeline = _RecordingPipeline()

    response = asyncio.run(serve_base._predict(_request(client_disconnects=True), pipeline, False))

    assert response.status_code == 499
    assert download == {"started": True, "finished": False}
    assert pipeline.calls == 0


def test_disconnect_after_chip_download_skips_predict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fair.serve import base as serve_base

    _patch_fetch_chips(monkeypatch, tmp_path)
    monkeypatch.setattr(serve_base, "load_session", lambda model_uri: object())
    pipeline = _RecordingPipeline()

    response = asyncio.run(serve_base._predict(_request(client_disconnects=True), pipeline, False))

    assert response.status_code == 499
    assert pipeline.calls == 0


def test_connected_client_gets_predictions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fair.serve import base as serve_base

    _patch_fetch_chips(monkeypatch, tmp_path)
    monkeypatch.setattr(serve_base, "load_session", lambda model_uri: object())
    pipeline = _RecordingPipeline()

    response = asyncio.run(serve_base._predict(_request(client_disconnects=False), pipeline, False))

    assert response.status_code == 200
    assert pipeline.calls == 1


def test_cancelled_handler_cancels_chip_download(monkeypatch: pytest.MonkeyPatch) -> None:
    from fair.serve import base as serve_base

    download_started = asyncio.Event()
    download_cancelled = False

    async def slow_fetch_chips(imagery: dict[str, str], bbox: list[float], zoom: int, out_dir: str) -> dict[str, str]:
        nonlocal download_cancelled
        download_started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            download_cancelled = True
            raise
        return {name: out_dir for name in imagery}

    monkeypatch.setattr(serve_base, "_fetch_chips", slow_fetch_chips)
    monkeypatch.setattr(serve_base, "load_session", lambda model_uri: object())

    async def cancel_mid_download() -> None:
        handler = asyncio.ensure_future(
            serve_base._predict(_request(client_disconnects=False), _RecordingPipeline(), False)
        )
        await download_started.wait()
        handler.cancel()
        with pytest.raises(asyncio.CancelledError):
            await handler
        assert download_cancelled

    asyncio.run(cancel_mid_download())


def test_predict_passes_each_input_chips_directory_by_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fair.serve import base as serve_base

    chips_calls = _patch_fetch_chips(monkeypatch, tmp_path)
    monkeypatch.setattr(serve_base, "load_session", lambda model_uri: object())
    pipeline = _RecordingPipeline()
    imagery = {"post": "https://post.example/{z}/{x}/{y}", "pre": "https://pre.example/{z}/{x}/{y}"}
    body = {**VALID_REQUEST, "imagery": imagery}

    response = asyncio.run(serve_base._predict(_request(client_disconnects=False, body=body), pipeline, False))

    assert response.status_code == 200
    assert chips_calls[0]["imagery"] == imagery
    out_dir = Path(chips_calls[0]["out_dir"])
    assert pipeline.input_images == {"post": str(out_dir / "post"), "pre": str(out_dir / "pre")}


def test_an_input_without_tiles_in_the_area_is_refused_before_predict(monkeypatch: pytest.MonkeyPatch) -> None:
    from fair.serve import base as serve_base

    async def fetch_without_pre_tiles(
        imagery: dict[str, str], bbox: list[float], zoom: int, out_dir: str
    ) -> dict[str, str]:
        chips_dirs = {name: Path(out_dir) / name for name in imagery}
        for chips_dir in chips_dirs.values():
            chips_dir.mkdir()
        (chips_dirs["post"] / "OAM-1-1-18.tif").touch()
        return {name: str(chips_dir) for name, chips_dir in chips_dirs.items()}

    monkeypatch.setattr(serve_base, "_fetch_chips", fetch_without_pre_tiles)
    monkeypatch.setattr(serve_base, "load_session", lambda model_uri: object())
    pipeline = _RecordingPipeline()
    imagery = {"post": "https://post.example/{z}/{x}/{y}", "pre": "https://pre.example/{z}/{x}/{y}"}
    body = {**VALID_REQUEST, "imagery": imagery}

    response = asyncio.run(serve_base._predict(_request(client_disconnects=False, body=body), pipeline, False))

    assert response.status_code == 422
    assert bytes(response.body) == b'{"error":"The imagery has no tiles in this area for input(s): pre"}'
    assert pipeline.calls == 0


def test_predict_reads_image_uri_as_the_image_input(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fair.serve import base as serve_base

    chips_calls = _patch_fetch_chips(monkeypatch, tmp_path)
    monkeypatch.setattr(serve_base, "load_session", lambda model_uri: object())
    pipeline = _RecordingPipeline()
    body = {key: value for key, value in VALID_REQUEST.items() if key != "imagery"}
    body["image_uri"] = "https://tiles.example.com/{z}/{x}/{y}.png"

    response = asyncio.run(serve_base._predict(_request(client_disconnects=False, body=body), pipeline, False))

    assert response.status_code == 200
    assert chips_calls[0]["imagery"] == {"image": body["image_uri"]}
    assert list(pipeline.input_images) == ["image"]


def test_fetch_chips_downloads_each_input_into_its_own_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import types

    from fair.serve import base as serve_base

    downloads: list[tuple[str, str]] = []

    async def fake_download_tiles(*, tms: str, zoom: int, out: str, bbox: list[float], georeference: bool) -> str:
        downloads.append((tms, out))
        return out

    tms_module = types.ModuleType("geomltoolkits.downloader.tms")
    tms_module.download_tiles = fake_download_tiles  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "geomltoolkits.downloader.tms", tms_module)
    imagery = {"post": "https://post.example/{z}/{x}/{y}", "pre": "https://pre.example/{z}/{x}/{y}"}

    chips_dirs = asyncio.run(serve_base._fetch_chips(imagery, [85.5, 27.6, 85.52, 27.63], 18, str(tmp_path)))

    assert chips_dirs == {"post": str(tmp_path / "post"), "pre": str(tmp_path / "pre")}
    assert sorted(downloads) == [(imagery["post"], str(tmp_path / "post")), (imagery["pre"], str(tmp_path / "pre"))]


def test_fetch_chips_raises_the_failed_download_error_and_cancels_the_others(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import types

    from fair.serve import base as serve_base

    cancelled: list[str] = []

    async def fake_download_tiles(*, tms: str, zoom: int, out: str, bbox: list[float], georeference: bool) -> str:
        if "pre" in tms:
            raise FileNotFoundError("tile server returned 404 for pre")
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(tms)
            raise
        return out

    tms_module = types.ModuleType("geomltoolkits.downloader.tms")
    tms_module.download_tiles = fake_download_tiles  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "geomltoolkits.downloader.tms", tms_module)
    imagery = {"post": "https://post.example/{z}/{x}/{y}", "pre": "https://pre.example/{z}/{x}/{y}"}

    with pytest.raises(FileNotFoundError, match="404 for pre"):
        asyncio.run(serve_base._fetch_chips(imagery, [85.5, 27.6, 85.52, 27.63], 18, str(tmp_path)))
    assert cancelled == [imagery["post"]]


class _SlowPipeline:
    def predict(self, session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.5)
        return {"type": "FeatureCollection", "features": []}


def test_event_loop_stays_responsive_while_a_prediction_is_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fair.serve import base as serve_base

    _patch_fetch_chips(monkeypatch, tmp_path)

    def slow_load_session(model_uri: str) -> object:
        time.sleep(0.5)
        return object()

    monkeypatch.setattr(serve_base, "load_session", slow_load_session)

    async def scenario() -> float:
        prediction = asyncio.ensure_future(
            serve_base._predict(_request(client_disconnects=False), _SlowPipeline(), False)
        )
        ticks = [time.monotonic()]
        while not prediction.done():
            await asyncio.sleep(0.02)
            ticks.append(time.monotonic())
        assert (await prediction).status_code == 200
        return max(b - a for a, b in itertools.pairwise(ticks))

    assert asyncio.run(scenario()) < 0.2


class _IntervalRecordingPipeline:
    def __init__(self) -> None:
        self.intervals: list[tuple[float, float]] = []

    def predict(self, session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        time.sleep(0.3)
        self.intervals.append((started, time.monotonic()))
        return {"type": "FeatureCollection", "features": []}


def test_concurrent_requests_run_predictions_one_at_a_time(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fair.serve import base as serve_base

    _patch_fetch_chips(monkeypatch, tmp_path)
    monkeypatch.setattr(serve_base, "load_session", lambda model_uri: object())
    pipeline = _IntervalRecordingPipeline()

    async def scenario() -> None:
        await asyncio.gather(
            serve_base._predict(_request(client_disconnects=False), pipeline, False),
            serve_base._predict(_request(client_disconnects=False), pipeline, False),
        )

    asyncio.run(scenario())

    first, second = sorted(pipeline.intervals)
    assert first[1] <= second[0]


@pytest.mark.parametrize(
    ("cpu_max", "expected"),
    [("200000 100000\n", 2), ("150000 100000\n", 1), ("50000 100000\n", 1), ("max 100000\n", None), (None, None)],
    ids=["two-cpus", "fraction-rounds-down", "under-one-cpu", "no-quota", "no-cgroup-v2"],
)
def test_cgroup_cpu_count_reads_whole_cpus_from_the_cgroup_quota(
    tmp_path: Path, cpu_max: str | None, expected: int | None
):
    from fair.serve.base import _cgroup_cpu_count

    path = tmp_path / "cpu.max"
    if cpu_max is not None:
        path.write_text(cpu_max)
    assert _cgroup_cpu_count(path) == expected


class _CountingPipeline:
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return {"type": "FeatureCollection", "features": [], "run": self.calls}


def test_a_repeated_request_is_answered_from_the_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fair.serve import base as serve_base

    chips_calls = _patch_fetch_chips(monkeypatch, tmp_path)
    monkeypatch.setattr(serve_base, "load_session", lambda model_uri: object())
    pipeline = _CountingPipeline()
    request = {**VALID_REQUEST, "params": {"a": 1, "b": 2}}
    reordered = {**VALID_REQUEST, "params": {"b": 2, "a": 1}}

    async def scenario() -> list[Any]:
        return [
            await serve_base._predict(_request(client_disconnects=False, body=body), pipeline, False)
            for body in (request, reordered)
        ]

    first, again = asyncio.run(scenario())

    assert first.status_code == again.status_code == 200
    assert again.body == first.body
    assert pipeline.calls == len(chips_calls) == 1


def test_a_changed_request_runs_the_model_again(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fair.serve import base as serve_base

    _patch_fetch_chips(monkeypatch, tmp_path)
    monkeypatch.setattr(serve_base, "load_session", lambda model_uri: object())
    pipeline = _CountingPipeline()
    changed = {**VALID_REQUEST, "params": {"confidence_threshold": 0.7}}

    async def scenario() -> None:
        for body in (VALID_REQUEST, changed):
            await serve_base._predict(_request(client_disconnects=False, body=body), pipeline, False)

    asyncio.run(scenario())

    assert pipeline.calls == 2


def test_a_failed_prediction_is_not_cached(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fair.serve import base as serve_base

    _patch_fetch_chips(monkeypatch, tmp_path)
    pipeline = _CountingPipeline()

    def missing_model(model_uri: str) -> object:
        raise OSError("model missing")

    async def predict() -> Any:
        return await serve_base._predict(_request(client_disconnects=False), pipeline, False)

    monkeypatch.setattr(serve_base, "load_session", missing_model)
    assert asyncio.run(predict()).status_code == 500
    monkeypatch.setattr(serve_base, "load_session", lambda model_uri: object())
    assert asyncio.run(predict()).status_code == 200
    assert pipeline.calls == 1
