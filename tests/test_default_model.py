"""Default model selection and the one-time switch from the old default."""
import json

import pytest

from utils import config


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def write_config(home, data):
    path = home / ".config" / "ctrlspeak" / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def test_new_install_defaults_to_cohere_nano(home):
    assert config.get_preferred_model() == "cohere-nano"


@pytest.mark.parametrize("old_default", ["parakeet", "cohere"])
def test_saved_old_default_switches_to_cohere_nano_once(home, old_default):
    path = write_config(home, {"first_run_completed": True, "preferred_model": old_default})

    assert config.get_preferred_model() == "cohere-nano"
    assert json.loads(path.read_text())["preferred_model"] == "cohere-nano"

    # A user who picks Parakeet after the switch keeps it.
    config.set_preferred_model("parakeet")
    assert config.get_preferred_model() == "parakeet"


def test_other_saved_model_is_kept(home):
    path = write_config(home, {"first_run_completed": True, "preferred_model": "whisper"})

    assert config.get_preferred_model() == "whisper"
    assert json.loads(path.read_text())["default_model"] == "cohere-nano"


def test_v1_9_config_switches_from_cohere_to_cohere_nano(home):
    write_config(home, {"preferred_model": "cohere", "default_model": "cohere"})

    assert config.get_preferred_model() == "cohere-nano"
