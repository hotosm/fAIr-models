OCI_IMAGE_INDEX_TYPE = "application/vnd.oci.image.index.v1+json"

MLM_SCHEMA = "https://stac-extensions.github.io/mlm/v1.5.1/schema.json"
VERSION_SCHEMA = "https://stac-extensions.github.io/version/v1.2.0/schema.json"
CLASSIFICATION_SCHEMA = "https://stac-extensions.github.io/classification/v2.0.0/schema.json"
FILE_SCHEMA = "https://stac-extensions.github.io/file/v2.1.0/schema.json"
LABEL_SCHEMA = "https://stac-extensions.github.io/label/v1.0.1/schema.json"
WEB_MAP_LINKS_SCHEMA = "https://stac-extensions.github.io/web-map-links/v1.3.0/schema.json"
SCIENTIFIC_SCHEMA = "https://stac-extensions.github.io/scientific/v1.0.0/schema.json"
PROJECTION_SCHEMA = "https://stac-extensions.github.io/projection/v2.0.0/schema.json"
TABLE_SCHEMA = "https://stac-extensions.github.io/table/v1.2.0/schema.json"
PARQUET_MEDIA_TYPE = "application/vnd.apache.parquet"
PMTILES_MEDIA_TYPE = "application/vnd.pmtiles"
COG_MEDIA_TYPE = "image/tiff; application=geotiff; profile=cloud-optimized"
RASTER_SCHEMA = "https://stac-extensions.github.io/raster/v1.1.0/schema.json"
DATACUBE_SCHEMA = "https://stac-extensions.github.io/datacube/v2.3.0/schema.json"
TILED_ASSETS_SCHEMA = "https://stac-extensions.github.io/tiled-assets/v1.0.0/schema.json"

FAIR_BASE_MODEL_SCHEMA = "https://hotosm.github.io/fAIr-models/schemas/v1.0.0/base-model/schema.json"
FAIR_LOCAL_MODEL_SCHEMA = "https://hotosm.github.io/fAIr-models/schemas/v1.1.0/local-model/schema.json"
# v1.0.0 local-model items carry no splits asset and stay valid.
FAIR_LOCAL_MODEL_SCHEMAS = (
    "https://hotosm.github.io/fAIr-models/schemas/v1.0.0/local-model/schema.json",
    FAIR_LOCAL_MODEL_SCHEMA,
)
FAIR_DATASET_SCHEMA = "https://hotosm.github.io/fAIr-models/schemas/v1.0.0/dataset/schema.json"

BASE_MODEL_EXTENSIONS = [
    MLM_SCHEMA,
    VERSION_SCHEMA,
    CLASSIFICATION_SCHEMA,
    FILE_SCHEMA,
    RASTER_SCHEMA,
    FAIR_BASE_MODEL_SCHEMA,
]
LOCAL_MODEL_EXTENSIONS = [
    MLM_SCHEMA,
    VERSION_SCHEMA,
    CLASSIFICATION_SCHEMA,
    FILE_SCHEMA,
    RASTER_SCHEMA,
    FAIR_LOCAL_MODEL_SCHEMA,
]
DATASET_EXTENSIONS = [LABEL_SCHEMA, FILE_SCHEMA, VERSION_SCHEMA, FAIR_DATASET_SCHEMA]

# Property `adapt_features` sets to the model class value.
LABEL_CLASS_PROPERTY = "label"

BASE_MODELS_COLLECTION = "base-models"
LOCAL_MODELS_COLLECTION = "local-models"
DATASETS_COLLECTION = "datasets"
PREDICTIONS_COLLECTION = "predictions"

CONTAINER_REGISTRIES = ("ghcr.io", "docker.io", "quay.io")

TRAINING_ASSET = "mlm:training"
INFERENCE_ASSET = "mlm:inference"
# Full toolchain image for batch predictions of a model that has no training runtime.
BATCH_INFERENCE_ASSET = "batch-inference"
