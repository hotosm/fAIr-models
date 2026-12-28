import hashlib
import os
from pathlib import Path

import onnx
import pytest

from models.heimdall_tents.compatible_export import compatible_graph


def _real_parent_bytes(checkpoint):
    if "HEIMDALL_TEST_BASE_CHECKPOINT" not in os.environ:
        # Regenerate the ONNX graph from the hash-pinned checkpoint.
        import json
        from urllib.parse import urlsplit
        from urllib.request import urlopen

        from models.heimdall_tents.fusion_model import unpack_checkpoint
        from models.heimdall_tents.model.export import export_onnx

        root = Path(__file__).resolve().parents[1]
        href = json.loads((root / "stac-item.json").read_text())["assets"]["checkpoint"]["href"]
        if href == "../../assets/checkpoint.pt":
            data = (root / href).read_bytes()
        else:
            url = urlsplit(href)
            if url.scheme != "https" or url.username or url.password or url.query:
                pytest.fail("A public, pinned HTTPS checkpoint is required")
            with urlopen(href, timeout=90) as response:
                data = response.read(256 * 1024 * 1024)
        assert hashlib.sha256(data).hexdigest() == "818860cb48affd2d31ab4340c7d4d41f492d40689f28372f9bd846517a34c35a"
        encoded = export_onnx(unpack_checkpoint(data)[0])
        assert hashlib.sha256(encoded).hexdigest() == "d5841b302c2bd0ad7a19a30db5c278d567ea28586a0c2e216999a2838038d102"
        return encoded
    path = Path(os.environ.get("HEIMDALL_TEST_PARENT_ONNX", str(checkpoint.with_name("model.onnx"))))
    if not path.is_file():
        pytest.fail("The original ONNX parent is required for the frozen graph checks")
    encoded = path.read_bytes()
    assert hashlib.sha256(encoded).hexdigest() == "d5841b302c2bd0ad7a19a30db5c278d567ea28586a0c2e216999a2838038d102"
    return encoded


@pytest.fixture
def parent_graph(base_model_weights):
    return onnx.load_from_string(_real_parent_bytes(base_model_weights))


@pytest.fixture(scope="session")
def mutation_input(base_model_weights):
    """Require an accepted, unmodified graph before any single-fault refusal test."""
    if "HEIMDALL_TEST_BASE_CHECKPOINT" in os.environ:
        return _real_parent_bytes(base_model_weights)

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
