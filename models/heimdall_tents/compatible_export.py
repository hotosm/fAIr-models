"""Exact fixed-contract ONNX spelling conversion; never changes trained tensors."""

import hashlib

import onnx
from onnx import helper

from .model.export import export_onnx


def compatible_graph(encoded):
    model = onnx.load_from_string(encoded)
    onnx.checker.check_model(model)

    def dims(v):
        d = v.type.tensor_type.shape.dim
        if any(not x.HasField("dim_value") for x in d):
            raise ValueError("Dynamic contract refused")
        return [x.dim_value for x in d]

    if (
        len(model.graph.input) != 1
        or dims(model.graph.input[0]) != [1, 3, 256, 256]
        or len(model.graph.output) != 1
        or dims(model.graph.output[0]) != [1, 2, 256, 256]
    ):
        raise ValueError("Fixed batch-one RGB/logit contract required")
    before = {w.name: hashlib.sha256(w.SerializeToString()).hexdigest() for w in model.graph.initializer}
    io = [v.SerializeToString() for v in [*model.graph.input, *model.graph.output]]
    producers = {out: n for n in model.graph.node for out in n.output}
    expected = {f"/encoder/encoder/layer.{i}/attention/attention/MatMul_1" for i in range(12)}
    nodes = [n for n in model.graph.node if n.name in expected]
    if len(nodes) != 12 or {n.name for n in nodes} != expected:
        raise ValueError("Exactly twelve pinned attention contractions required")
    for node in nodes:
        if node.op_type != "MatMul" or node.domain or len(node.input) != 2 or len(node.output) != 1 or node.attribute:
            raise ValueError("Contraction structure changed")
        probability = producers[node.input[0]]
        casts = 0
        while probability.op_type == "Cast":
            if (
                len(probability.input) != 1
                or helper.get_attribute_value(next(a for a in probability.attribute if a.name == "to")) != 1
            ):
                raise ValueError("Probability cast changed")
            probability = producers[probability.input[0]]
            casts += 1
        if (
            casts != 2
            or probability.op_type != "Softmax"
            or helper.get_attribute_value(next(a for a in probability.attribute if a.name == "axis")) != -1
        ):
            raise ValueError("Probability axis/cast chain changed")
        value = producers[node.input[1]]
        if value.op_type != "Transpose" or list(
            helper.get_attribute_value(next(a for a in value.attribute if a.name == "perm"))
        ) != [0, 2, 1, 3]:
            raise ValueError("Value axes changed")
        node.op_type = "Einsum"
        node.attribute.append(helper.make_attribute("equation", "bhqk,bhkd->bhqd"))
    if before != {w.name: hashlib.sha256(w.SerializeToString()).hexdigest() for w in model.graph.initializer}:
        raise ValueError("Initializer mutation")
    if io != [v.SerializeToString() for v in [*model.graph.input, *model.graph.output]]:
        raise ValueError("I/O mutation")
    onnx.checker.check_model(model)
    return model.SerializeToString()


def export_compatible_onnx(model):
    return compatible_graph(export_onnx(model))
