# Archived models

Retired models, kept for reference. CI does not build, test, validate or lint anything in this folder, and the
`fair-py-ops` Python package does not include it. Each model's `stac-item.json` carries `"deprecated": true`.

Published images in `ghcr.io/hotosm/fair-models` stay available.

To restore a model, move its folder back to `models/` and set `"deprecated": false` in its `stac-item.json`.
