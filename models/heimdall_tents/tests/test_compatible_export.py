import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import numpy as np
import onnx
import pytest

from models.heimdall_tents.compatible_export import compatible_graph


def _asset(key, expected, override):
    asset = json.loads((Path(__file__).parents[1] / "stac-item.json").read_text())["assets"][key]
    href = asset["href"]
    assert asset["file:checksum"] == "1220" + expected
    if override in os.environ:
        data = Path(os.environ[override]).read_bytes()
    else:
        url = urlsplit(href)
        if url.scheme != "https" or url.username or url.password or url.query:
            pytest.fail("A public, pinned HTTPS asset is required")
        with urlopen(href, timeout=90) as response:
            data = response.read(asset["file:size"] + 1)
    assert len(data) == asset["file:size"] and hashlib.sha256(data).hexdigest() == expected
    return data


@pytest.fixture(scope="module")
def published():
    return _asset(
        "model", "f20a848a130bb8bb2a00e4fc79b728eef36fc4af7eb3350a32db1e72447afd37", "HEIMDALL_TEST_PUBLISHED_ONNX"
    )


def _real_parent_bytes(published):
    # Only the converted graph is distributed. Invert its 12 rewrites and
    # require the original byte digest before testing the forward conversion.
    if "HEIMDALL_TEST_PARENT_ONNX" in os.environ:
        encoded = Path(os.environ["HEIMDALL_TEST_PARENT_ONNX"]).read_bytes()
    else:
        model = onnx.load_from_string(published)
        nodes = [node for node in model.graph.node if node.op_type == "Einsum"]
        assert len(nodes) == 12
        for node in nodes:
            assert len(node.attribute) == 1 and node.attribute[0].s == b"bhqk,bhkd->bhqd"
            node.op_type = "MatMul"
            node.ClearField("attribute")
        encoded = model.SerializeToString()
    assert hashlib.sha256(encoded).hexdigest() == "d5841b302c2bd0ad7a19a30db5c278d567ea28586a0c2e216999a2838038d102"
    return encoded


@pytest.fixture
def parent_graph(published):
    return onnx.load_from_string(_real_parent_bytes(published))


def test_fresh_checkpoint_export_parity(published):
    """Fresh exporters must preserve the graph contract and logits across platforms."""
    import torch

    from models.heimdall_tents.endpoint import session
    from models.heimdall_tents.fusion_model import unpack_checkpoint
    from models.heimdall_tents.model.core import preprocess_rgb
    from models.heimdall_tents.model.export import export_onnx

    checkpoint = _asset(
        "checkpoint",
        "818860cb48affd2d31ab4340c7d4d41f492d40689f28372f9bd846517a34c35a",
        "HEIMDALL_TEST_BASE_CHECKPOINT",
    )
    net, _ = unpack_checkpoint(checkpoint)
    del checkpoint
    parent = export_onnx(net)
    fresh = compatible_graph(parent)

    def signature(raw):
        graph = onnx.load_from_string(raw).graph
        return (
            [v.SerializeToString() for v in [*graph.input, *graph.output]],
            [(n.domain, n.op_type, len(n.input), len(n.output)) for n in graph.node],
            sorted((w.data_type, tuple(w.dims)) for w in graph.initializer),
        )

    assert signature(fresh) == signature(published)
    rgb = np.random.default_rng(42).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    inputs = [preprocess_rgb(x)[None] for x in (rgb, np.flip(rgb, axis=1))]
    with torch.inference_mode():
        expected = [net(torch.from_numpy(x)).numpy() for x in inputs]
    for raw in (parent, fresh, published):
        runtime = session(raw)
        for x, ref in zip(inputs, expected, strict=True):
            actual = runtime.run(["logits"], {"image": x})[0]
            assert np.isfinite(actual).all() and np.isfinite(ref).all()
            np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_array_equal(actual[:, 1] >= actual[:, 0], ref[:, 1] >= ref[:, 0])
        del runtime


@pytest.fixture(scope="module")
def mutation_input(base_model_weights, published):
    """Require an accepted, unmodified graph before any single-fault refusal test."""
    if "HEIMDALL_TEST_BASE_CHECKPOINT" in os.environ:
        return _real_parent_bytes(published)

    from models.heimdall_tents.fusion_model import unpack_checkpoint
    from models.heimdall_tents.model.export import export_onnx

    net, record = unpack_checkpoint(base_model_weights.read_bytes())
    assert record["lineage"]["kind"] == "synthetic_unit_test_only"
    encoded = export_onnx(net)
    converted = onnx.load_from_string(compatible_graph(encoded))
    onnx.checker.check_model(converted)
    assert sum(n.op_type == "Einsum" for n in converted.graph.node) == 12
    return encoded


@pytest.fixture
def mutation_graph(mutation_input):
    return onnx.load_from_string(mutation_input)


def test_exact_verified_conversion(parent_graph):
    converted = compatible_graph(parent_graph.SerializeToString())
    assert hashlib.sha256(converted).hexdigest() == "f20a848a130bb8bb2a00e4fc79b728eef36fc4af7eb3350a32db1e72447afd37"


def test_missing_contraction_refused(mutation_graph):
    n = next(n for n in mutation_graph.graph.node if n.name.endswith("/layer.0/attention/attention/MatMul_1"))
    n.name = "unexpected"
    with pytest.raises(ValueError, match="twelve"):
        compatible_graph(mutation_graph.SerializeToString())


def test_changed_probability_type_refused(mutation_graph):
    n = next(n for n in mutation_graph.graph.node if n.name.endswith("/layer.0/attention/attention/Cast_1"))
    next(a for a in n.attribute if a.name == "to").i = 11
    with pytest.raises(ValueError, match="cast"):
        compatible_graph(mutation_graph.SerializeToString())


def test_dynamic_input_refused(mutation_graph):
    mutation_graph.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    with pytest.raises(ValueError, match="Dynamic"):
        compatible_graph(mutation_graph.SerializeToString())
