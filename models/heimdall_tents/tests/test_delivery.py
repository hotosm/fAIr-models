"""Check exact cohort binding without downloads, model weights or optimization."""

import json
from pathlib import Path

import pytest

from models.heimdall_tents import reviewed


def test_distinct_decoders_preserve_semantics(monkeypatch):
    base = json.loads((reviewed.ROOT / "stac-item.json").read_bytes())
    hp = {k[9:]: v for k, v in base["properties"]["mlm:hyperparameters"].items() if k.startswith("training.")}
    old = reviewed.profile(hp)
    new = reviewed.profile(hp, reviewed.DELIVERY_150)
    assert old["chips"].keys() == new["chips"].keys()
    for name, row in old["chips"].items():
        assert {key for key in row if row[key] != new["chips"][name][key]} == {"file", "rgb"}
    assert old == reviewed.profile(hp)
    with pytest.raises(ValueError, match="unknown linked delivery"):
        reviewed.profile(hp, "0" * 64)

    paths = [Path(name) for name in old["chips"]]
    originals = {n: r["file"] for n, r in old["chips"].items()}
    current = {n: r["file"] for n, r in new["chips"].items()}
    sidecars = {n + ".aux.xml": r["aux"] for n, r in old["chips"].items()}
    files = {**originals, **sidecars}
    real_hash = reviewed.filehash
    monkeypatch.setattr(reviewed, "filehash", lambda p: files[p.name] if p.name in files else real_hash(p))
    monkeypatch.setattr(reviewed, "inspect_plan", lambda paths, labels, hp, p: {})
    assert "delivery_sha256" not in reviewed.plan(paths, None, hp)
    files.update(current)
    assert reviewed.plan(paths[::-1], None, hp)["delivery_sha256"] == reviewed.DELIVERY_150
    for name in originals:
        for value in [originals[name], "0" * 64]:
            files[name] = value
            with pytest.raises(ValueError, match="unverified stock JPEG"):
                reviewed.plan(paths, None, hp)
        files[name] = current[name]
    for bad in [paths[:-1], paths + paths[:1]]:
        with pytest.raises(ValueError, match="roster"):
            reviewed.plan(bad, None, hp)
    files[next(iter(sidecars))] = "0" * 64
    with pytest.raises(ValueError, match="unverified stock JPEG"):
        reviewed.plan(paths, None, hp)
