from models.cohere_nano import CohereNanoModel
from models.factory import ModelFactory
from models.registry import get_model_metadata


def test_cohere_nano_registry_entry():
    meta = get_model_metadata("cohere-nano")
    assert meta.repo_id == "CohereLabs/cohere-transcribe-2.0-nano"
    assert get_model_metadata("CohereLabs/cohere-transcribe-2.0-nano") is meta


def test_factory_builds_cohere_nano_without_loading_weights():
    model = ModelFactory.get_model("cohere-nano")
    assert isinstance(model, CohereNanoModel)
    assert model.model_name == "CohereLabs/cohere-transcribe-2.0-nano"
    assert model.backend_model is None
