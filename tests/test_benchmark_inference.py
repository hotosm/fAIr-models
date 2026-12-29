import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "benchmark_inference", Path(__file__).parent.parent / "scripts" / "benchmark_inference.py"
)
assert _spec is not None and _spec.loader is not None
benchmark_inference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(benchmark_inference)


def test_item_mismatches_names_a_missing_or_stale_value_and_accepts_matching_ones() -> None:
    measured = {"mlm:total_parameters": 1000, "fair:flops": 2000}

    stale = benchmark_inference.item_mismatches({"mlm:total_parameters": 999}, measured)

    assert stale == [
        "mlm:total_parameters is 999; the model measures 1000",
        "fair:flops is None; the model measures 2000",
    ]
    assert benchmark_inference.item_mismatches(dict(measured), measured) == []
