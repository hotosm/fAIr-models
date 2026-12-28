"""Round-trip and export only on a fitting chip before any development predictions."""

import gc

import numpy as np
import torch
from onnxruntime import ExecutionMode, GraphOptimizationLevel, InferenceSession, SessionOptions

from .compatible_export import export_compatible_onnx
from .fusion_model import pack_checkpoint, unpack_checkpoint
from .model.core import preprocess_rgb
from .predict import postprocess
from .reviewed import digest, require


def session(blob):
    opts = SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = GraphOptimizationLevel.ORT_DISABLE_ALL
    return InferenceSession(blob, sess_options=opts, providers=["CPUExecutionProvider"])


def verify_endpoint(model, rgb, state):
    x = torch.from_numpy(preprocess_rgb(rgb)[None])
    raw = pack_checkpoint(model)
    restored, record = unpack_checkpoint(raw)
    receipt = dict(state_sha256=state, checkpoint=digest(raw), arm="train-only", pixels=65536)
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
    return receipt
