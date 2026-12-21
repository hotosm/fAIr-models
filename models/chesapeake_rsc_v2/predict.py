"""Prediction for ChesapeakeRSC v2 roads. Serving imports this module, so it imports nothing from ZenML."""

from .inference import postprocess as postprocess
from .inference import predict as predict
from .inference import preprocess as preprocess
