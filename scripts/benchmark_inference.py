"""Time predict on 25 sample chips in the inference image (time); report time, parameters and FLOPs (report)."""

import argparse
import contextlib
import importlib
import inspect
import io
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.request import urlopen

TILES = 25
REPEATS = 3
LIMIT_SECONDS = 120  # reported, not enforced, until every model meets it


def chips_dir(sample: Path, input_name: str) -> Path:
    from fair.stac.inputs import IMAGE_INPUT, SINGLE_CHIPS_ASSET, input_chips_asset

    if input_name == IMAGE_INPUT and (sample / SINGLE_CHIPS_ASSET).is_dir():
        return sample / SINGLE_CHIPS_ASSET
    return sample / input_chips_asset(input_name)


def central_chips(sample: Path, input_names: list[str], out_dir: Path) -> list[float]:
    """Link the TILES sample chips nearest the sample's centre into out_dir/<input>; return their bbox."""
    import rasterio
    from rasterio.warp import transform_bounds

    bounds = {}
    for chip in chips_dir(sample, input_names[0]).glob("*.tif"):
        with rasterio.open(chip) as source:
            bounds[chip.name] = transform_bounds(source.crs, "EPSG:4326", *source.bounds)
    if len(bounds) < TILES:
        raise RuntimeError(
            f"{chips_dir(sample, input_names[0])} holds {len(bounds)} chips; the benchmark needs {TILES}"
        )
    west, south, east, north = zip(*bounds.values(), strict=True)
    centre = ((min(west) + max(east)) / 2, (min(south) + max(north)) / 2)
    nearest = sorted(
        bounds, key=lambda n: math.dist(centre, ((bounds[n][0] + bounds[n][2]) / 2, (bounds[n][1] + bounds[n][3]) / 2))
    )
    names = nearest[:TILES]
    for input_name in input_names:
        (out_dir / input_name).mkdir()
        for name in names:
            chip = chips_dir(sample, input_name) / name
            if not chip.is_file():
                raise RuntimeError(f"{chip} is missing; every input needs the same chip names")
            (out_dir / input_name / name).symlink_to(chip.resolve())
    chosen = [bounds[name] for name in names]
    return [min(b[0] for b in chosen), min(b[1] for b in chosen), max(b[2] for b in chosen), max(b[3] for b in chosen)]


class RecordingSession:
    """Forwards to an ONNX Runtime session and records the input shapes of each `run`."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self.feeds: list[dict[str, list[int]]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    def run(self, output_names: Any, input_feed: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        self.feeds.append({name: list(value.shape) for name, value in input_feed.items()})
        return self._session.run(output_names, input_feed, *args, **kwargs)


def time_predict(args: argparse.Namespace) -> None:
    from fair.params import inference_params
    from fair.serve.base import load_session

    item = json.loads(Path(args.stac_item).read_text())
    params = inference_params(item["properties"]["mlm:hyperparameters"])
    input_names = [entry["name"] for entry in item["properties"]["mlm:input"]]
    pipeline = importlib.import_module(args.model_module)
    session = RecordingSession(load_session(args.model_uri))

    with tempfile.TemporaryDirectory() as tmp:
        bbox = central_chips(Path(args.sample), input_names, Path(tmp))
        chips = {name: str(Path(tmp) / name) for name in input_names}
        kwargs = {"bbox": bbox} if "bbox" in inspect.signature(pipeline.predict).parameters else {}
        pipeline.predict(session, chips, params, **kwargs)
        seconds = []
        for _ in range(REPEATS):
            session.feeds.clear()
            start = time.perf_counter()
            pipeline.predict(session, chips, params, **kwargs)
            seconds.append(time.perf_counter() - start)
    if not session.feeds:
        raise RuntimeError(f"{args.model_module}.predict made no ONNX session.run call")
    result = {"predict_seconds": seconds, "forward_passes": len(session.feeds), "first_pass": session.feeds[0]}
    Path(args.output).write_text(json.dumps(result, indent=2))


COMPUTE_OPS = {"Conv", "ConvTranspose", "MatMul", "Gemm", "Einsum", "Attention"}
WEIGHT_TYPES = {1, 10, 11, 16}  # onnx.TensorProto FLOAT, FLOAT16, DOUBLE, BFLOAT16


def count_parameters(model: Any) -> int:
    return sum(math.prod(tensor.dims) for tensor in model.graph.initializer if tensor.data_type in WEIGHT_TYPES)


def count_flops(model: Any, input_shapes: dict[str, list[int]]) -> int:
    import onnx
    import onnxsim
    from onnx_opcounter import calculate_macs

    # Shapes computed inside the graph (a detector's resize) stay unknown to onnx-opcounter until folded.
    model, valid = onnxsim.simplify(model, overwrite_input_shapes=input_shapes)
    if not valid:
        raise SystemExit("FLOPs not counted: onnxsim could not validate the folded model")
    # onnx-opcounter counts an unknown dimension as 0, so that node adds no MACs (onnx_opcounter.py, v0.1.0).
    inferred = onnx.shape_inference.infer_shapes(model, data_prop=True)
    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in [*inferred.graph.value_info, *inferred.graph.output]
    }
    unshaped = sorted(
        {
            node.op_type
            for node in inferred.graph.node
            if node.op_type in COMPUTE_OPS and any(not shapes.get(out) or 0 in shapes[out] for out in node.output)
        }
    )
    if unshaped:
        raise SystemExit(f"FLOPs not counted: output shapes of {', '.join(unshaped)} stay unknown after folding")
    # onnx-opcounter prints "Unsupported op: <type>" and guesses that op's MACs (onnx_opcounter.py, v0.1.0).
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        macs = calculate_macs(model)
    lines = printed.getvalue().splitlines()
    unsupported = sorted(
        {line.removeprefix("Unsupported op: ") for line in lines if line.startswith("Unsupported op: ")}
    )
    if unsupported or macs == 0:
        raise SystemExit(f"FLOPs not counted: onnx-opcounter does not support {', '.join(unsupported) or 'this graph'}")
    return 2 * macs


def item_mismatches(properties: dict[str, Any], measured: dict[str, int]) -> list[str]:
    return [
        f"{key} is {properties.get(key)}; the model measures {value}"
        for key, value in measured.items()
        if properties.get(key) != value
    ]


def report(args: argparse.Namespace) -> None:
    import onnx

    result = json.loads(Path(args.result).read_text())
    seconds = result["predict_seconds"]
    median = statistics.median(seconds)
    with urlopen(args.model_uri) as response:
        model = onnx.load_model_from_string(response.read())
    measured = {
        "mlm:total_parameters": count_parameters(model),
        "fair:flops": count_flops(model, result["first_pass"]),
    }
    print("| | |\n|---|---|")
    print(f"| Predict on {TILES} sample chips, median of {len(seconds)} | {median:.2f} s |")
    print(f"| Forward passes | {result['forward_passes']} |")
    print(f"| Parameters | {measured['mlm:total_parameters'] / 1e6:.2f} M |")
    print(f"| FLOPs per forward pass at {result['first_pass']} | {measured['fair:flops'] / 1e9:.1f} G |")
    if median > LIMIT_SECONDS:
        print(f"\nOver budget: predict took {median:.1f} s on {TILES} chips; the budget is {LIMIT_SECONDS} s.")
    errors = item_mismatches(json.loads(Path(args.stac_item).read_text())["properties"], measured)
    if errors:
        raise SystemExit("\n".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)

    timing = commands.add_parser("time")
    timing.add_argument("--model-module", required=True)
    timing.add_argument("--model-uri", required=True)
    timing.add_argument("--stac-item", required=True)
    timing.add_argument("--sample", required=True, help="the model's sample, unpacked by fair.sample.unpack_sample")
    timing.add_argument("--output", required=True)
    timing.set_defaults(func=time_predict)

    summary = commands.add_parser("report")
    summary.add_argument("result")
    summary.add_argument("--model-uri", required=True)
    summary.add_argument("--stac-item", required=True)
    summary.set_defaults(func=report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
