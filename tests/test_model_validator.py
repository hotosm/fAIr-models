from __future__ import annotations

from pathlib import Path

from fair.utils.model_validator import REQUIRED_FILES, REQUIRED_TEST_FUNCTIONS, _find_decorated_names, validate_model


class TestFindDecoratedNames:
    def test_finds_pipeline_functions(self) -> None:
        source = """
from zenml import pipeline

@pipeline
def training_pipeline(): ...

@pipeline
def inference_pipeline(): ...

def helper(): ...
"""
        assert _find_decorated_names(source, "pipeline") == {"training_pipeline", "inference_pipeline"}

    def test_dotted_decorator(self) -> None:
        source = """
import zenml

@zenml.pipeline
def training_pipeline(): ...
"""
        assert _find_decorated_names(source, "pipeline") == {"training_pipeline"}

    def test_finds_step_functions(self) -> None:
        source = """
from zenml import step

@step
def split_dataset(): ...

@step
def train_model(): ...
"""
        assert _find_decorated_names(source, "step") == {"split_dataset", "train_model"}

    def test_ignores_other_decorators(self) -> None:
        source = """
@step
def train_model(): ...
"""
        assert _find_decorated_names(source, "pipeline") == set()


def _scaffold(tmp_path: Path) -> None:
    """Create all required files except pipeline.py."""
    (tmp_path / "README.md").write_text("# Model\n")
    (tmp_path / "predict.py").write_text("def predict(session, input_images, params): ...\n")
    (tmp_path / "stac-item.json").write_text(
        '{"assets": {"checkpoint": {"href": "https://example.com/weights.pt"}, '
        '"model": {"href": "https://example.com/model.onnx"}, '
        '"mlm:training": {"href": "ghcr.io/hotosm/fair-models/example:v1"}}}\n'
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_steps.py").write_text(
        "def test_split_dataset(): ...\n"
        "def test_train_model(): ...\n"
        "def test_evaluate_model(): ...\n"
        "def test_export_onnx(): ...\n"
    )


class TestValidateModel:
    def test_valid_model(self, tmp_path: Path) -> None:
        _scaffold(tmp_path)
        pipeline_file = tmp_path / "pipeline.py"
        pipeline_file.write_text("""
from zenml import pipeline, step

@step
def split_dataset(): ...

@pipeline
def training_pipeline(): ...

@pipeline
def inference_pipeline(): ...
""")
        assert validate_model(tmp_path) == []

    def test_missing_pipeline_py(self, tmp_path: Path) -> None:
        _scaffold(tmp_path)
        errors = validate_model(tmp_path)
        assert len(errors) == 1
        assert "missing pipeline.py" in errors[0]

    def test_missing_inference(self, tmp_path: Path) -> None:
        _scaffold(tmp_path)
        (tmp_path / "pipeline.py").write_text("""
from zenml import pipeline, step

@step
def split_dataset(): ...

@pipeline
def training_pipeline(): ...
""")
        errors = validate_model(tmp_path)
        assert len(errors) == 1
        assert "inference_pipeline" in errors[0]

    def test_missing_split_dataset(self, tmp_path: Path) -> None:
        _scaffold(tmp_path)
        (tmp_path / "pipeline.py").write_text("""
from zenml import pipeline

@pipeline
def training_pipeline(): ...

@pipeline
def inference_pipeline(): ...
""")
        errors = validate_model(tmp_path)
        assert len(errors) == 1
        assert "split_dataset" in errors[0]

    def test_missing_all_entrypoints(self, tmp_path: Path) -> None:
        _scaffold(tmp_path)
        (tmp_path / "pipeline.py").write_text("x = 1\n")
        errors = validate_model(tmp_path)
        assert len(errors) == 3

    def test_syntax_error(self, tmp_path: Path) -> None:
        _scaffold(tmp_path)
        (tmp_path / "pipeline.py").write_text("def (broken")
        errors = validate_model(tmp_path)
        assert len(errors) == 1
        assert "syntax error" in errors[0]

    def test_missing_all_files(self, tmp_path: Path) -> None:
        errors = validate_model(tmp_path)
        assert len(errors) == len(REQUIRED_FILES)
        for filename in REQUIRED_FILES:
            assert any(filename in e for e in errors)

    def test_missing_readme_only(self, tmp_path: Path) -> None:
        (tmp_path / "predict.py").write_text("def predict(session, input_images, params): ...\n")
        (tmp_path / "stac-item.json").write_text(
            '{"assets": {"checkpoint": {"href": "https://example.com/weights.pt"}, '
            '"model": {"href": "https://example.com/model.onnx"}, '
            '"mlm:training": {"href": "ghcr.io/hotosm/fair-models/example:v1"}}}\n'
        )
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        (tests_dir / "test_steps.py").write_text(
            "def test_split_dataset(): ...\n"
            "def test_train_model(): ...\n"
            "def test_evaluate_model(): ...\n"
            "def test_export_onnx(): ...\n"
        )
        (tmp_path / "pipeline.py").write_text("""
from zenml import pipeline, step

@step
def split_dataset(): ...

@pipeline
def training_pipeline(): ...

@pipeline
def inference_pipeline(): ...
""")
        errors = validate_model(tmp_path)
        assert len(errors) == 1
        assert "README.md" in errors[0]

    def test_validates_real_example(self) -> None:
        model_dir = Path(__file__).resolve().parent.parent / "models" / "dinov3_convnext_buildings"
        assert validate_model(model_dir) == []


class TestValidateTestSteps:
    def test_missing_test_dir(self, tmp_path: Path) -> None:
        _scaffold(tmp_path)
        (tmp_path / "tests").rename(tmp_path / "_tests_bak")
        (tmp_path / "pipeline.py").write_text("""
from zenml import pipeline, step

@step
def split_dataset(): ...

@pipeline
def training_pipeline(): ...

@pipeline
def inference_pipeline(): ...
""")
        errors = validate_model(tmp_path)
        assert any("missing tests/test_steps.py" in e for e in errors)

    def test_missing_test_functions(self, tmp_path: Path) -> None:
        _scaffold(tmp_path)
        (tmp_path / "tests" / "test_steps.py").write_text("def test_split_dataset(): ...\n")
        (tmp_path / "pipeline.py").write_text("""
from zenml import pipeline, step

@step
def split_dataset(): ...

@pipeline
def training_pipeline(): ...

@pipeline
def inference_pipeline(): ...
""")
        errors = validate_model(tmp_path)
        missing = [e for e in errors if "missing test function" in e]
        assert len(missing) == len(REQUIRED_TEST_FUNCTIONS) - 1

    def test_valid_test_steps(self, tmp_path: Path) -> None:
        _scaffold(tmp_path)
        (tmp_path / "pipeline.py").write_text("""
from zenml import pipeline, step

@step
def split_dataset(): ...

@pipeline
def training_pipeline(): ...

@pipeline
def inference_pipeline(): ...
""")
        assert validate_model(tmp_path) == []

    def test_syntax_error_in_test(self, tmp_path: Path) -> None:
        _scaffold(tmp_path)
        (tmp_path / "tests" / "test_steps.py").write_text("def (broken\n")
        (tmp_path / "pipeline.py").write_text("""
from zenml import pipeline, step

@step
def split_dataset(): ...

@pipeline
def training_pipeline(): ...

@pipeline
def inference_pipeline(): ...
""")
        errors = validate_model(tmp_path)
        assert any("syntax error" in e for e in errors)


def _scaffold_prediction_only(tmp_path: Path, pipeline_source: str, test_source: str) -> None:
    (tmp_path / "README.md").write_text("# Model\n")
    (tmp_path / "stac-item.json").write_text(
        '{"assets": {"model": {"href": "https://example.com/model.onnx"}, '
        '"mlm:inference": {"href": "ghcr.io/hotosm/fair-models/example:v1-inference"}}}\n'
    )
    (tmp_path / "pipeline.py").write_text(pipeline_source)
    (tmp_path / "predict.py").write_text("def predict(session, input_images, params): ...\n")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_steps.py").write_text(test_source)


_INFERENCE_ONLY_PIPELINE = """
from zenml import pipeline, step

@step
def run_inference(): ...

@pipeline
def inference_pipeline(): ...
"""


class TestValidatePredictionOnlyModel:
    def test_an_inference_pipeline_and_an_inference_test_are_enough(self, tmp_path: Path) -> None:
        _scaffold_prediction_only(tmp_path, _INFERENCE_ONLY_PIPELINE, "def test_run_inference(): ...\n")

        assert validate_model(tmp_path) == []

    def test_the_inference_pipeline_is_still_required(self, tmp_path: Path) -> None:
        _scaffold_prediction_only(tmp_path, "from zenml import step\n", "def test_run_inference(): ...\n")

        assert validate_model(tmp_path) == [f"{tmp_path.name}: missing @pipeline function 'inference_pipeline'"]

    def test_the_inference_test_is_required(self, tmp_path: Path) -> None:
        _scaffold_prediction_only(tmp_path, _INFERENCE_ONLY_PIPELINE, "def test_something_else(): ...\n")

        assert validate_model(tmp_path) == [
            f"{tmp_path.name}: missing test function 'test_run_inference' in tests/test_steps.py"
        ]


class TestValidatePredictModule:
    def _model(self, tmp_path: Path, predict_source: str) -> Path:
        _scaffold(tmp_path)
        (tmp_path / "pipeline.py").write_text(
            "from zenml import pipeline, step\n\n@step\ndef split_dataset(): ...\n\n"
            "@pipeline\ndef training_pipeline(): ...\n\n@pipeline\ndef inference_pipeline(): ...\n"
        )
        (tmp_path / "predict.py").write_text(predict_source)
        return tmp_path

    def test_a_predict_module_without_zenml_is_valid(self, tmp_path: Path) -> None:
        assert (
            validate_model(self._model(tmp_path, "import numpy\n\ndef predict(session, images, params): ...\n")) == []
        )

    def test_importing_zenml_inside_a_function_is_reported(self, tmp_path: Path) -> None:
        model = self._model(tmp_path, "def predict(session, images, params):\n    from zenml import step\n")
        assert any("predict.py imports zenml" in e for e in validate_model(model))

    def test_mlflow_reached_through_a_sibling_module_is_reported(self, tmp_path: Path) -> None:
        model = self._model(tmp_path, "from .post import predict\n")
        (model / "post.py").write_text("import mlflow\n\ndef predict(session, images, params): ...\n")
        assert any("post.py imports mlflow" in e for e in validate_model(model))

    def test_predict_must_be_exposed(self, tmp_path: Path) -> None:
        model = self._model(tmp_path, "def run(session, images, params): ...\n")
        assert any("must define or import predict()" in e for e in validate_model(model))

    def test_fair_zenml_is_reported(self, tmp_path: Path) -> None:
        model = self._model(tmp_path, "from fair import client\n\ndef predict(session, images, params): ...\n")
        assert any("predict.py imports fair.client" in e for e in validate_model(model))

    def test_a_model_module_imported_by_absolute_name_is_followed(self, tmp_path: Path) -> None:
        model = self._model(tmp_path, f"from models.{tmp_path.name}.post import predict\n")
        (model / "post.py").write_text("from fair.zenml.steps import x\n\ndef predict(session, images, params): ...\n")
        assert any("post.py imports fair.zenml.steps" in e for e in validate_model(model))

    def test_a_model_subpackage_is_checked(self, tmp_path: Path) -> None:
        model = self._model(tmp_path, "from .heads import predict\n")
        (model / "heads").mkdir()
        (model / "heads" / "__init__.py").write_text("from .core import predict\n")
        (model / "heads" / "core.py").write_text("import mlflow\n\ndef predict(session, images, params): ...\n")
        assert any("heads/core.py imports mlflow" in e for e in validate_model(model))

    def test_predict_bound_by_assignment_is_accepted(self, tmp_path: Path) -> None:
        model = self._model(
            tmp_path, "def _make():\n    return lambda session, images, params: {}\n\npredict = _make()\n"
        )
        assert validate_model(model) == []
