"""RF-DETR Base boat detector: a prediction-only model, so offline inference is its only pipeline."""

from typing import Annotated, Any

from zenml import pipeline, step

from fair.inference import predict_in_blocks

from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    return predict_in_blocks(predict, load_session(model_uri), input_images, inference_params)


@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> None:
    run_inference(model_uri=model_uri, input_images=input_images, inference_params=inference_params)
