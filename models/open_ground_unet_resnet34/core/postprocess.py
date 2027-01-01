import numpy as np
from pyproj import Geod, Transformer
from rasterio.features import shapes
from scipy import ndimage
from shapely import STRtree, maximum_inscribed_circle, snap, transform, union_all
from shapely.geometry import mapping, shape
from shapely.geometry.polygon import orient


def interior_width_m(geometry):
    """Largest inscribed-circle diameter, respecting holes; not a bounding-box width.

    This detects a wide core, not whether a complete rectangular court fits.
    Width is measured on the unsimplified geometry in a local metre projection.
    """
    centre = geometry.centroid
    local = f"+proj=aeqd +lat_0={centre.y} +lon_0={centre.x} +datum=WGS84 +units=m"
    forward = Transformer.from_crs(4326, local, always_xy=True).transform
    metric = transform(geometry, forward, interleaved=False)
    return max(
        (2 * maximum_inscribed_circle(part, tolerance=0.01).length for part in _parts(metric)),
        default=0.0,
    )


def area_m2(geometry):
    """Geodesic polygon area, with consistent ring orientation (including holes)."""
    if geometry.geom_type == "Polygon":
        return abs(Geod(ellps="WGS84").geometry_area_perimeter(orient(geometry, 1))[0])
    return sum(area_m2(part) for part in geometry.geoms)


def _parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if hasattr(geometry, "geoms"):
        return [part for member in geometry.geoms for part in _parts(member)]
    return []


def _simplify_metres(geometry, tolerance):
    if not tolerance:
        return geometry
    centre = geometry.centroid
    local = f"+proj=aeqd +lat_0={centre.y} +lon_0={centre.x} +datum=WGS84 +units=m"
    forward = Transformer.from_crs(4326, local, always_xy=True).transform
    backward = Transformer.from_crs(local, 4326, always_xy=True).transform
    metric = transform(geometry, forward, interleaved=False)
    simplified = metric.simplify(tolerance, preserve_topology=True)
    return transform(simplified, backward, interleaved=False)


def trim_narrow_connections(geometry, width_m):
    """Open with a metric disk, clipped to the input to preserve exclusions."""
    if width_m < 0 or not np.isfinite(width_m):
        raise ValueError("connection_width_m must be finite and nonnegative")
    if not width_m or geometry.is_empty:
        return geometry
    centre = geometry.centroid
    local = f"+proj=aeqd +lat_0={centre.y} +lon_0={centre.x} +datum=WGS84 +units=m"
    forward = Transformer.from_crs(4326, local, always_xy=True).transform
    backward = Transformer.from_crs(local, 4326, always_xy=True).transform
    metric = transform(geometry, forward, interleaved=False)
    radius = width_m / 2
    opened = metric.buffer(-radius).buffer(radius).intersection(metric)
    return transform(opened, backward, interleaved=False)


def finalize_features(
    features,
    min_areas=None,
    simplify_m=0.16,
    *,
    clip=None,
    coverage=None,
    min_width_m=15.0,
    connection_width_m=0.0,
):
    """Join touching same-class WGS84 polygons, then filter and simplify.

    Optional metric opening trims narrow connections only at terminal joining.
    Each resulting polygon must qualify separately. No maximum area or hole filling. A <=1e-8 degree vertex
    snap repairs projection roundoff at partial chip edges (about 1 mm or less).
    Point-touching pieces
    share a component, matching the raster extractor's 8-connectivity.
    With coverage supplied, undersized boundary components remain pending;
    finalize ALL batch outputs without coverage to apply the terminal filter.
    Area decisions always use unsimplified geometry. Overlapping input pieces
    are unioned for area; confidence is input-piece-area weighted.
    """
    min_areas = {0: 420.0, 3: 420.0} if min_areas is None else min_areas
    if connection_width_m < 0 or not np.isfinite(connection_width_m):
        raise ValueError("connection_width_m must be finite and nonnegative")
    if min_width_m < 0 or not np.isfinite(min_width_m):
        raise ValueError("min_width_m must be finite and nonnegative")
    if simplify_m < 0 or not np.isfinite(simplify_m):
        raise ValueError("simplify_m must be finite and nonnegative")
    if any(value < 0 or not np.isfinite(value) for value in min_areas.values()):
        raise ValueError("Minimum areas must be finite and nonnegative")
    grouped = {}
    for feature in features:
        props = feature["properties"]
        geometry = shape(feature["geometry"])
        if not geometry.is_valid:
            raise ValueError("Invalid polygon in postprocessing input")
        if clip is not None:
            geometry = geometry.intersection(clip)
        for part in _parts(geometry):
            class_id = props.get("class", props.get("class_id"))
            confidence = props.get("confidence")
            grouped.setdefault(int(class_id), []).append((part, float(confidence) if confidence is not None else None))
    result = []
    for class_id, entries in sorted(grouped.items()):
        geometries = [entry[0] for entry in entries]
        # A projected straight edge is slightly curved in WGS84. Adjacent pieces
        # with different vertices may otherwise have a microscopic gap. Snap
        # nearby vertices onto the common seam without buffering entire regions.
        original_tree = STRtree(geometries)
        aligned = []
        tolerance = 1e-8  # degrees; <= ~1.1 mm, much smaller than an 8 cm pixel
        for i, geometry in enumerate(geometries):
            nearby = [
                geometries[int(j)]
                for j in original_tree.query(geometry, predicate="dwithin", distance=tolerance)
                if int(j) != i
            ]
            corrected = snap(geometry, union_all(nearby), tolerance) if nearby else geometry
            aligned.append(corrected if corrected.is_valid else geometry)
        geometries = aligned
        tree = STRtree(geometries)
        parents = list(range(len(entries)))

        def root(i, parents=parents):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        for i, geometry in enumerate(geometries):
            for j in tree.query(geometry, predicate="intersects"):
                parents[root(int(j))] = root(i)
        components = {}
        for i in range(len(entries)):
            components.setdefault(root(i), []).append(i)
        for indices in components.values():
            geometry = union_all([geometries[i] for i in indices])
            if coverage is None and connection_width_m and area_m2(geometry) < min_areas.get(class_id, 0):
                continue
            # Defer opening until all batches have joined; per-chip erosion cuts seams.
            cleaned = trim_narrow_connections(geometry, connection_width_m) if coverage is None else geometry
            parts = _parts(cleaned) if connection_width_m and coverage is None else [cleaned]
            for geometry in parts:
                measured_area = area_m2(geometry)
                boundary = coverage is not None and geometry.distance(coverage.boundary) <= tolerance
                pending = bool(boundary and measured_area < min_areas.get(class_id, 0))
                if measured_area < min_areas.get(class_id, 0) and not pending:
                    continue
                width = interior_width_m(geometry) if min_width_m or coverage is None else None
                narrow = width is not None and width < min_width_m
                if narrow and not boundary:
                    continue
                weights = [area_m2(geometries[i]) for i in indices]
                confidence = (
                    float(np.average([entries[i][1] for i in indices], weights=weights))
                    if all(entries[i][1] is not None for i in indices)
                    else None
                )
                # Never simplify intermediate batches: doing so could break their seams.
                geometry = _simplify_metres(geometry, simplify_m if coverage is None else 0)
                result.append(
                    {
                        "type": "Feature",
                        "geometry": mapping(geometry),
                        "properties": {
                            "class": class_id,
                            "confidence": confidence,
                            "area_m2": float(area_m2(geometry)),
                            "component_area_m2": float(measured_area),
                            "area_filter_pending": int(pending),
                            "width_filter_pending": int(narrow and boundary),
                            "interior_width_m": width,
                            "minimum_width_m": float(min_width_m),
                            "connection_width_m": float(connection_width_m if coverage is None else 0),
                            "simplify_tolerance_m": float(simplify_m if coverage is None else 0),
                        },
                    }
                )
    return {"type": "FeatureCollection", "features": result}


def polygons(probabilities, valid, crs, affine, class_id, threshold, min_area):
    selected = (probabilities.argmax(0) == class_id) & (probabilities[class_id] >= threshold) & valid
    components, _ = ndimage.label(selected, structure=np.ones((3, 3), dtype=np.uint8))
    to_wgs84 = Transformer.from_crs(crs, 4326, always_xy=True).transform
    geod = Geod(ellps="WGS84")
    pieces, areas = [], {}
    # Use valid 4-connected outlines, but filter the shared 8-connected component by area.
    for geometry, value in shapes(components.astype(np.int32), mask=selected, transform=affine, connectivity=4):
        component = int(value)
        polygon = orient(transform(shape(geometry), to_wgs84, interleaved=False), sign=1.0)
        area = abs(geod.geometry_area_perimeter(polygon)[0])
        pieces.append((component, polygon, area))
        areas[component] = areas.get(component, 0.0) + area
    counts = np.bincount(components.ravel())
    sums = np.bincount(components.ravel(), weights=probabilities[class_id].ravel())
    return [
        {
            "type": "Feature",
            "geometry": mapping(polygon),
            "properties": {
                "class": class_id,
                "confidence": float(np.clip(sums[component] / counts[component], 0, 1)),
                "area_m2": float(area),
                "component_area_m2": float(areas[component]),
            },
        }
        for component, polygon, area in pieces
        if areas[component] >= min_area
    ]
