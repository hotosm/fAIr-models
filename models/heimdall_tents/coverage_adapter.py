"""Check the sample against its independent coverage digest before using labels."""

import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from . import ci_zeeburg as ci


def digest(v):
    return hashlib.sha256(v).hexdigest()


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


# Match registered inputs to the demonstration hashes before reading the masks.
TRUST = {
    "source": "bcbd6d85d7a461df437fab7ddfc4587bd8e2c6bcfe57e310b22257dc81441bab",
    "source_receipt": "5fcda4f43641dd92d577ba5df887ee21a74b120badea49bb570f9b83f7c44b1d",
    "consensus": "5e88ea7673b71862024b940dadd1f822520db052f4db790c9f4138750ff8a92c",
    "raw": "a6526393b89d6fe837257e5f262e0cf7edbc1cf6cdab4fb582a57f6467043f60",
    "pin": "05693965c8d0f74cef2bae6f7ff0a640911b502d5c11e0c963abac6c0bb0a032",
    "chips": "c1c392d1153f700b2c741872bd33c5588a4511d97d10464140872f7edfd08d99",
    "adapted": "36c4ac73e3bdfeec34fe9045cf6063c1076a97097bf36b3b7feca1510476f110",
    "files": {
        "labels.parquet": "11922d89c4da3f66f21f54fadfcf0831fae4abb7b833238402fe0e8baa5206b5",
        "stac-item.json": "c889e31fb5ae0d6d29385fb731dff5b3d36f5027743e1fbefc85c7b46df32c0b",
        "image.tif": "34d5e141697f9cc05d8be6fd07506967f46c930817a990a73e6265ca05e2725a",
    },
    "parent": "995536ad33d64617051aea30438af6f7449e4520fac78593521b4befe98954dd",
    "bytes": 302693,
    "groups": {
        "train": {"chips": 15, "empty": 0, "pixels": {"1": 21801, "0": 170871, "255": 790368}},
        "excluded": {"chips": 5, "empty": 0, "pixels": {"1": 35972, "0": 1529, "255": 290179}},
        "val": {"chips": 5, "empty": 0, "pixels": {"1": 11054, "0": 64488, "255": 252138}},
    },
}
# Partial labels may lose their metadata in transit. Never reinterpret the demo area as exhaustive.
DEMO_BOUNDS = (5.066070556640625, 51.663398952137776, 5.067787170410156, 51.664463721205614)
PIN = TRUST["pin"]
ADAPTED = TRUST["adapted"]
CHIPS = TRUST["chips"]
# Identical source COG and 25 XYZ windows. Linux amd64 serializes two affine TIFF tags differently.
LINUX_AMD64_CHIPS = "9c7484b877ef1cd44e4c8efb9bd58c7714aab6be827b15c07c7734839d811b8d"
# Exact lossless full-footprint import from the same hash-pinned PDOK receipt.
DIRECT_CHIPS = "bef61ceb1b98362a3f0da9cd4ad2b03a9a2106ecba0fbc14373bed1dfaa0af35"
# Only reviewed, independently approved (adapted label SHA256, tile manifest SHA256) pairs.
COMPLETE = frozenset()
# Pinned independent HOT integration fixture. Never accept real or mixed imagery here.
TOY_LABELS = "bafc26d626749bc88ed8f2d1c1e0c0adafa2aa827b64f5ef5a19bfac762a75c3"


def verify_artificial(paths, labels):
    import mercantile
    import rasterio

    from .fair_data import label_features, read_chip

    roster = {f"OAM-{x}-262144-19.tif": x for x in (262144, 262145, 262160, 262161)}
    if len(paths) != 4 or {p.name for p in paths} != set(roster):
        raise ValueError("Synthetic roster mismatch")
    ref = np.full((3, 256, 256), 45, np.uint8)
    ref[:, 80:160, 72:152] = 220
    features = label_features(labels)
    for path in paths:
        with rasterio.open(path) as ds:
            bounds = mercantile.bounds(roster[path.name], 262144, 19)
            if (
                ds.crs.to_epsg() != 4326
                or not np.allclose(ds.bounds, bounds, atol=1e-12, rtol=0)
                or ds.dtypes != ("uint8",) * 3
                or not np.array_equal(ds.read(), ref)
            ):
                raise ValueError("Synthetic data mismatch")
        if not np.array_equal(read_chip(path, features)[1], (ref[0] == 220).astype(np.uint8)):
            raise ValueError("Synthetic target mismatch")


# Independently pinned native explicit-ignore datasets. Empty in production.
# Each identity binds label bytes, complete chip bytes and per-chip target hashes.
EXPLICIT_TARGETS = {}


def label_file(path):
    path = Path(path)
    if path.is_dir():
        (path,) = path.glob("*.geojson")
    return path


# HOT --sample only. Pinned software rendering from verified dated source responses.
# No inference of coverage from missing classes or from a downloaded dataset.
SAMPLE_PROFILE = {
    "labels": "63f0857f30790b1a74105e307b3aa2e772c641c60782f4ea43b2e5178e1c7840",
    "chips": "9f39d8c601fcd613d5eec2759183b3743af6d478a723f7e7ba5190ccf34e2487",
    "pixels": "a6b508ca47ac59db987b170f28d7398e9126e3bc97c51f8bd8ed6147b3824b61",
    "source": "717e686720640daedf6e2f4f5b92f439ab608e267051cdf1620fd46d3b6690d5",
}


# Full-grid fAIr API rendering of the dated imagery. Bind JPEGs, decoded RGB and GDAL sidecars.
API_RENDERING = {
    "chips": "9467f1d470d97936750e23208e3cce1de4dbc7617dbcf74e715732ce14f00c19",
    "pixels": "a8c2eb4b086a48e66cf32473ef72b590535368a63a1ae354430b1b9816ba89a6",
    "aux": "a445e707eb91a2f16b0efd16ce9e3c54c7874903e606e64e93cf01041c37753f",
}


def check_rendering(paths, profile=SAMPLE_PROFILE):
    import rasterio

    hashes = {}
    for path in paths:
        with rasterio.open(path) as src:
            if src.count != 3 or not np.all(src.dataset_mask() == 255):
                raise ValueError("Rendered sample validity mismatch")
            hashes[path.name] = digest(src.read().tobytes())
    if digest(canonical(hashes)) != profile["pixels"]:
        raise ValueError("Rendered sample pixels mismatch")


def bind(features, path):
    p = label_file(path)
    if digest(p.read_bytes()) == TOY_LABELS or digest(p.read_bytes()) in {
        pair[0] for pair in (*COMPLETE, *EXPLICIT_TARGETS)
    }:
        if any("coverage_v1" in f["properties"] for f in json.loads(p.read_bytes())["features"]):
            raise ValueError("Unexpected partial metadata")
        return features
    if digest(p.read_bytes()) == SAMPLE_PROFILE["labels"]:
        original = Path(__file__).with_name("finetune-labels.geojson")
        raw = original.read_bytes()
        if digest(raw) != SAMPLE_PROFILE["source"]:
            raise ValueError("Original coverage reference mismatch")
        expected = json.loads(raw)["features"]
        if len(features) != len(expected) or any(
            value != 1
            or geom != row["geometry"]
            or row["properties"]["class"] != "tent"
            or row["properties"]["human_verified"] is not True
            or row["properties"]["status"] != "conditional AI proposal, material unconfirmed"
            for (geom, value), row in zip(features, expected, strict=True)
        ):
            raise ValueError("Class or geometry changed during materialization")
        return Features(features, original)
    return Features(features, p)


def roster(paths):
    if len(set(p.name for p in paths)) != len(paths):
        raise ValueError("Duplicate chip")
    return digest(canonical({p.name: digest(p.read_bytes()) for p in paths}))


class Features(list):
    def __init__(self, features, path):
        super().__init__(features)
        path = Path(path)
        if path.is_dir():
            (path,) = path.glob("*.geojson")
        raw = path.read_bytes()
        self.zeeburg = digest(raw) == ci.LABELS
        rows = json.loads(raw)["features"]
        blocks = [r["properties"]["coverage_v1"] for r in rows if "coverage_v1" in r["properties"]]
        if len(blocks) != 1 or digest(canonical(blocks[0])) != (ci.PIN if self.zeeburg else PIN):
            raise ValueError("Missing, duplicate or unpinned coverage")
        self.tiles = blocks[0]
        if not self.tiles or any(v != 1 for g, v in features):
            raise ValueError("Requires actual tent polygons")

    def zeeburg_pixel_shapes(self, path):
        """Map the pinned WGS84 polygons to their reviewed pixel grid."""
        from fractions import Fraction

        row = self.tiles.get(Path(path).name)
        if not self.zeeburg or not row:
            raise ValueError("Missing Zeeburg coverage grid")
        a, b, c, d, e, f = row["grid"][:6]
        if b or d or a <= 0 or e >= 0:
            raise ValueError("Expected a north-up Zeeburg grid")

        # Some edges pass through pixel centers. Reproduce the original fused
        # inverse affine on every CPU by rounding the multiply-add only once.
        def axis(scale, origin):
            factor = Fraction(1.0 / scale)
            offset = Fraction(-origin / scale)
            return lambda value: float(Fraction(value) * factor + offset)

        col, line = axis(a, c), axis(e, f)
        shapes = []
        for geometry, value in self:
            if geometry["type"] != "Polygon":
                raise ValueError("Expected a Zeeburg polygon")
            rings = [[(col(x), line(y)) for x, y in ring] for ring in geometry["coordinates"]]
            shapes.append(({"type": "Polygon", "coordinates": rings}, value))
        return shapes

    def apply(self, src, path, mask):
        row = self.tiles.get(Path(path).name)
        if (
            not row
            or src.crs.to_epsg() != 4326
            or not np.allclose(tuple(src.transform), row["grid"], rtol=0, atol=1e-12)
        ):
            raise ValueError("Coverage grid mismatch")
        bits = base64.b64decode(row["known"], validate=True)
        if len(bits) != 8192:
            raise ValueError("Invalid bit count")
        known = np.unpackbits(np.frombuffer(bits, dtype=np.uint8)).reshape(256, 256).astype(bool)
        if self.zeeburg:
            if src.driver != "GTiff" or src.nodata is not None or not np.all(src.read_masks() == 255):
                raise ValueError("Zeeburg chip validity changed")
            if bool(known.any()) != (Path(path).name in ci.SUPPORTED.values()):
                raise ValueError("Unexpected Zeeburg supervision")
        elif not known.any():
            raise ValueError("Empty coverage")
        if np.any((mask == 1) & ~known) or np.any((mask == 255) & known):
            raise ValueError("Inconsistent coverage")
        mask[~known] = 255
        if digest(mask.tobytes()) != row["target"]:
            raise ValueError(f"Coverage target mismatch for {Path(path).name}")


def preflight(paths, labels, hp):
    from .fair_data import label_features, read_chip

    identity = (digest(label_file(labels).read_bytes()), roster(paths))
    if identity[0] == ci.LABELS or identity[1] == ci.CHIPS:
        if identity[0] != ci.LABELS:
            raise ValueError("Wrong Zeeburg labels")
        if not ci.enabled(hp) or "ci_proposal_only" in hp:
            raise ValueError("Wrong Zeeburg coverage mode")
        if hp.get("instance_review_sha256") or (label_file(labels).parent / "instance_review.json").exists():
            raise ValueError("No instance evaluation sidecar for exposed CI imagery")
        fs = label_features(labels)
        if not isinstance(fs, Features) or not fs.zeeburg or set(fs.tiles) != {p.name for p in paths}:
            raise ValueError("Zeeburg coverage roster mismatch")
        # The stock unpacker rewrites TIFFs. Bind every decoded pixel to its tile
        # name, including the buffer. read_chip also checks each grid and target.
        pixels = {p.name: digest(read_chip(p, fs)[0].tobytes()) for p in paths}
        if digest(canonical(pixels)) != ci.RGB_ROSTER:
            raise ValueError("Zeeburg decoded RGB roster mismatch")
        return True
    if identity[0] == TOY_LABELS:
        verify_artificial(paths, labels)
        return False
    if identity in EXPLICIT_TARGETS:
        if hp.get("ci_proposal_only") or hp.get("coverage_sha256"):
            raise ValueError("Explicit target profile mismatch")
        expected = EXPLICIT_TARGETS[identity]
        if set(expected) != {p.name for p in paths}:
            raise ValueError("Explicit roster mismatch")
        fs = label_features(labels)
        for p in paths:
            target = read_chip(p, fs)[1]
            if digest(target.astype(np.uint8).tobytes()) != expected[p.name]:
                raise ValueError("Explicit target mismatch")
        return False
    if identity in COMPLETE:
        if hp.get("ci_proposal_only") or hp.get("coverage_sha256"):
            raise ValueError("Complete profile mismatch")
        fs = label_features(labels)
        for p in paths:
            if np.any(read_chip(p, fs)[1] == 255):
                raise ValueError("Incomplete full review")
        return False
    demo = ("ci_proposal_only" not in hp and hp.get("licensed_complete_grid") is False) or (
        "licensed_complete_grid" not in hp and hp.get("ci_proposal_only") is True
    )
    if hp.get("coverage_sha256") != PIN or not demo:
        raise ValueError("Missing or wrong fixture pin")
    if identity == (SAMPLE_PROFILE["labels"], SAMPLE_PROFILE["chips"]):
        check_rendering(paths)
    elif identity == (SAMPLE_PROFILE["labels"], API_RENDERING["chips"]):
        aux = {p.name: digest(Path(str(p) + ".aux.xml").read_bytes()) for p in paths}
        if digest(canonical(aux)) != API_RENDERING["aux"]:
            raise ValueError("Changed importer georeferencing")
        check_rendering(paths, API_RENDERING)
    elif identity not in {(ADAPTED, CHIPS), (ADAPTED, LINUX_AMD64_CHIPS), (ADAPTED, DIRECT_CHIPS)}:
        raise ValueError("Unapproved labels or chips")
    fs = label_features(labels)
    if not isinstance(fs, Features):
        raise ValueError("Missing coverage records")
    if len(paths) != len(fs.tiles) or set(fs.tiles) != {p.name for p in paths}:
        raise ValueError("Coverage roster mismatch")
    for p in paths:
        read_chip(p, fs)
    return True
