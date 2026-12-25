"""Reusable ZenML steps for model developers.

load_model resolves a model from the ZenML artifact store using
either a direct artifact version ID or a URI fallback. The materializer
registered at training time handles deserialization — PyTorch, Keras,
TensorFlow, or any custom materializer works transparently.
"""

import importlib
from typing import Annotated, Any

from zenml import pipeline, step
from zenml.client import Client

from fair.inference import predict_in_blocks


@step
def load_model(
    model_uri: str,
    zenml_artifact_version_id: str = "",
) -> Any:
    """Resolve model from ZenML artifact store. Framework-agnostic via materializer."""
    client = Client()
    if zenml_artifact_version_id:
        art = client.get_artifact_version(zenml_artifact_version_id)
    else:
        results = client.list_artifact_versions(uri=model_uri)
        if not results:
            msg = f"No artifact found for URI: {model_uri}"
            raise RuntimeError(msg)
        art = results[0]
    return art.load()


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
    entrypoint: str,
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session
    from fair.utils.data import resolve_directory

    module, _, function = entrypoint.partition(":")
    predict = getattr(importlib.import_module(module), function)
    chips = {name: str(resolve_directory(href)) for name, href in input_images.items()}
    return predict_in_blocks(predict, load_session(model_uri), chips, inference_params)


@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
    entrypoint: str,
) -> None:
    run_inference(
        model_uri=model_uri,
        input_images=input_images,
        inference_params=inference_params,
        entrypoint=entrypoint,
    )
