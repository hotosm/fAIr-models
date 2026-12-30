"""Round-trip and export only on a fitting chip before any development predictions."""

import gc

import numpy as np
import torch
from onnxruntime import ExecutionMode, GraphOptimizationLevel, InferenceSession, SessionOptions

from .compatible_export import export_compatible_onnx
from .fusion_model import pack_checkpoint, unpack_checkpoint
from .model.core import preprocess_rgb
from .predict import postprocess
from .reviewed import digest, require, stable


def session(blob):
    opts = SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = GraphOptimizationLevel.ORT_DISABLE_ALL
    return InferenceSession(blob, sess_options=opts, providers=["CPUExecutionProvider"])


def state_digest(state_dict, encoder_config_json):
    """Bind every parameter and buffer, including type and shape before load_state_dict casts."""
    return stable(
        {
            "encoder": encoder_config_json,
            "tensors": {
                name: (str(v.dtype), list(v.shape), digest(v.detach().cpu().contiguous().numpy().tobytes()))
                for name, v in state_dict.items()
            },
        }
    )


def sealed_export(model, payload):
    """Use the exact graph checked before scoring, including in a fresh worker."""
    from .linked import validate_record
    from .native import frozen_hash

    record = payload["training_record"]
    validate_record(record)
    proof = record["export"]
    require(frozen_hash(model) == record["frozen_sha256"], "frozen state changed")
    correction = digest(
        b"".join(v.detach().cpu().contiguous().numpy().tobytes() for v in model.correction.parameters())
    )
    require(correction == record["endpoint_sha256"], "endpoint drift")
    require(
        state_digest(payload["state_dict"], payload["encoder_config_json"])
        == proof["model_sha256"]
        == state_digest(model.state_dict(), model.encoder_config_json),
        "sealed checkpoint changed",
    )
    data = payload.get("sealed_onnx")
    require(
        isinstance(data, torch.Tensor) and data.dtype == torch.uint8 and data.ndim == 1 and data.numel() > 0,
        "missing or invalid sealed ONNX",
    )
    blob = data.numpy().tobytes()
    require(digest(blob) == proof["onnx"], "sealed ONNX changed")
    return blob


def verify_endpoint(model, rgb, state):
    x = torch.from_numpy(preprocess_rgb(rgb)[None])
    raw = pack_checkpoint(model)
    restored, record = unpack_checkpoint(raw)
    receipt = dict(state_sha256=state, checkpoint=digest(raw), arm="train-only", pixels=65536)
    receipt["model_sha256"] = state_digest(record["state_dict"], record["encoder_config_json"])
    del raw, record
    with torch.no_grad():
        ref = model(x)
        require(torch.equal(ref, restored(x)), "checkpoint logits")
    blob = export_compatible_onnx(restored)
    del restored
    gc.collect()
    s = session(blob)
    actual = s.run(None, {s.get_inputs()[0].name: x.numpy()})[0]
    require(np.isfinite(actual).all() and np.allclose(actual, ref.numpy(), rtol=1e-4, atol=1e-4), "ONNX mismatch")
    receipt.update(
        onnx=digest(blob),
        max_absolute_logit_delta=float(np.max(np.abs(actual - ref.numpy()))),
        threshold_disagreements=int(np.sum(postprocess(actual, 0.5) != (ref.softmax(1)[:, 1].numpy() >= 0.5))),
    )
    require(receipt["threshold_disagreements"] == 0, "threshold drift")
    return receipt, blob
