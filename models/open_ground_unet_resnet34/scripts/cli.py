import argparse
import hashlib
import json
from pathlib import Path


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def main():
    from ..core.config import TRAINING_DEFAULTS

    parser = argparse.ArgumentParser(description="Train, export, and test the fAIr submission directly.")
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("prepare-sample")
    sample.add_argument("--out", type=Path, required=True)
    export = commands.add_parser("export")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument(
        "--trusted-legacy",
        action="store_true",
        help="Allow unpickling your trusted original training checkpoint",
    )
    for name in ("train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--chips", type=Path, required=True)
        command.add_argument("--labels", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--split", type=Path)
        if name == "train":
            command.add_argument("--epochs", type=int, default=TRAINING_DEFAULTS["epochs"])
            command.add_argument("--samples-per-epoch", type=int, default=0)
    prediction = commands.add_parser("predict")
    prediction.add_argument("--onnx", type=Path, required=True)
    prediction.add_argument("--chips", type=Path, required=True)
    prediction.add_argument("--out", type=Path, required=True)
    prediction.add_argument("--confidence-threshold", type=float, default=0.0)
    prediction.add_argument("--review-confidence-threshold", type=float, default=0.0)
    prediction.add_argument("--min-area-m2", type=float, default=420)
    prediction.add_argument("--review-min-area-m2", type=float, default=420)
    prediction.add_argument("--simplify-metres", type=float, default=0.16)
    prediction.add_argument("--min-width-m", type=float, default=15)
    prediction.add_argument("--connection-width-m", type=float, default=0)
    prediction.add_argument(
        "--finalize-output",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply final area/width filters and simplify after joining the requested area",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists; choose a new path")
    if args.command == "prepare-sample":
        from .sample_data import prepare_sample

        prepare_sample(args.out)
        return
    if args.command == "export":
        import numpy as np
        import onnx
        import onnxruntime as ort
        import torch
        from onnx_opcounter import calculate_macs, calculate_params

        from ..core.model import checkpoint_bytes, export_model, load_model

        torch.set_num_threads(2)
        model = load_model(args.checkpoint, trusted_legacy=args.trusted_legacy)
        checkpoint, compiled = checkpoint_bytes(model), export_model(model)
        session = ort.InferenceSession(compiled, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(42)
        difference = 0.0
        for batch in (1, 2):
            x = rng.standard_normal((batch, 3, 256, 256), dtype=np.float32)
            actual = np.asarray(session.run(None, {"image": x})[0])
            with torch.inference_mode():
                expected = model(torch.from_numpy(x)).numpy()
            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
            difference = max(difference, float(np.abs(actual - expected).max()))
        graph = onnx.load_from_string(compiled)
        graph.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
        graph = onnx.shape_inference.infer_shapes(graph)
        args.out.mkdir(parents=True)
        (args.out / "checkpoint.pt").write_bytes(checkpoint)
        (args.out / "model.onnx").write_bytes(compiled)
        write_json(
            args.out / "export.json",
            {
                "checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
                "onnx_sha256": hashlib.sha256(compiled).hexdigest(),
                "mlm:total_parameters": calculate_params(graph),
                "fair:flops": 2 * calculate_macs(graph),
                "onnx_max_absolute_error": difference,
            },
        )
    elif args.command == "predict":
        import onnxruntime as ort

        from ..predict import predict

        args.out.parent.mkdir(parents=True, exist_ok=True)
        session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
        result = predict(
            session,
            {"image": str(args.chips)},
            {
                "confidence_threshold": args.confidence_threshold,
                "review_confidence_threshold": args.review_confidence_threshold,
                "min_area_m2": args.min_area_m2,
                "review_min_area_m2": args.review_min_area_m2,
                "simplify_tolerance_m": args.simplify_metres,
                "min_width_m": args.min_width_m,
                "connection_width_m": args.connection_width_m,
                "finalize_output": int(args.finalize_output),
            },
        )
        write_json(args.out, result)
        print(f"Wrote {len(result['features'])} polygons to {args.out}")
    else:
        import onnxruntime as ort
        import torch

        from fair.stac.splits import spatial_split

        from ..core.dataset import ChipDataset, validate_split
        from ..core.evaluation import evaluate
        from ..core.model import export_model, load_model
        from ..core.training import fit
        from ..predict import chip_paths

        torch.set_num_threads(2)
        info = (
            json.loads(args.split.read_text())
            if args.split
            else spatial_split([p.name for p in chip_paths(args.chips)], 0.2, 0.1, 42, labels=str(args.labels))
        )
        validate_split(info)
        test = ChipDataset(args.chips, args.labels, info["test_chip_names"])
        if args.command == "train":
            from ..core.augmentation import RESOLUTION_AUGMENTATION

            train = ChipDataset(
                args.chips,
                args.labels,
                info["train_chip_names"],
                augment=True,
                augmentation_config=RESOLUTION_AUGMENTATION,
            )
            val = ChipDataset(args.chips, args.labels, info["val_chip_names"])

            def progress(epoch, loss, validation):
                print(
                    f"Epoch {epoch + 1}: train loss={loss:.4f}, "
                    f"val loss={validation['loss']:.4f}, candidate IoU={validation['candidate_iou']:.4f}",
                    flush=True,
                )

            trained, history = fit(
                args.checkpoint,
                train,
                val,
                {
                    "epochs": args.epochs,
                    "samples_per_epoch": args.samples_per_epoch,
                },
                progress,
            )
            args.out.mkdir(parents=True)
            (args.out / "checkpoint.pt").write_bytes(trained)
            (args.out / "model.onnx").write_bytes(export_model(load_model(trained)))
            write_json(args.out / "history.json", history)
            write_json(args.out / "split.json", info)
            checkpoint = trained
        else:
            args.out.mkdir(parents=True)
            checkpoint = args.checkpoint
        session = ort.InferenceSession(export_model(load_model(checkpoint)), providers=["CPUExecutionProvider"])
        metrics = evaluate(session, test)
        write_json(args.out / "metrics.json", metrics)
        if args.command == "train":
            base = ort.InferenceSession(
                export_model(load_model(args.checkpoint)),
                providers=["CPUExecutionProvider"],
            )
            write_json(args.out / "baseline_metrics.json", evaluate(base, test))
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
