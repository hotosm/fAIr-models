"""Reproduce one published fine-tuning recipe on a previously used development block."""

from .registry import NIJMEGEN, REGISTRY
from .reviewed import BASE, profile, require, stable

FIXED_EPOCH = 1
FROZEN_STATE = "f7abf74166d2c3507570e1c542f23d588b8ff394a0dab690d72bd14364f1573a"
SCOPE = "same-site-development"


def validate_scope(info, hp):
    p = profile(hp)
    require(
        info["profile_sha256"] == NIJMEGEN
        and info["coverage_registry"] == REGISTRY
        and info["linked_recipe"] == p["recipe"]
        and all(info[k] == v for k, v in p["buffered_split"].items())
        and info["complete_instances"] == {"train": 14, "val": 5},
        "fixed linked split",
    )
    rows = p["chips"]
    require(
        all(rows[n]["exposure"] == "spent-development" for n in info["val_chip_names"])
        and all(
            row["license"] == "CC-BY-4.0" and row["reviewed_area_verified"] is True
            for row in rows.values()
            if row["windows"]
        ),
        "linked coverage or provenance",
    )


def validate_export(state, proof):
    require(
        proof["arm"] == "train-only"
        and proof["state_sha256"] == state
        and proof["pixels"] == 65536
        and proof["threshold_disagreements"] == 0
        and len(proof["onnx"]) == 64
        and all(x in "0123456789abcdef" for x in proof["onnx"]),
        "fitting-chip export parity",
    )


def validate_record(r):
    """Check the record attached to this run, never compare against known scores."""
    validate_export(r["endpoint_sha256"], r["export"])
    require(
        r["mode"] == SCOPE
        and r["selected_epoch"] == FIXED_EPOCH
        and r["selected"] == r["endpoint"]
        and r["updates"] == len(r["curve"]) == 24
        and r["parameters"] == 1873
        and r["checkpoint"] == BASE
        and r["frozen_sha256"] == FROZEN_STATE
        and r["scored_once"] is True
        and r["record_digest"] == stable({k: v for k, v in r.items() if k != "record_digest"}),
        "linked training record mismatch",
    )
