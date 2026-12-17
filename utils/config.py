"""
Configuration management for ctrlSPEAK.
"""
import os
import json
import time
import logging

logger = logging.getLogger("ctrlspeak.config")

# Model used when the user has not chosen one.
DEFAULT_MODEL = "cohere"
# Model loaded when DEFAULT_MODEL cannot be downloaded (Cohere's weights are gated on Hugging Face).
FALLBACK_MODEL = "parakeet"
# Earlier releases saved this default into every config on first run.
PREVIOUS_DEFAULT_MODEL = "parakeet"

def get_config_path():
    """Get the path to the configuration file."""
    config_dir = os.path.expanduser("~/.config/ctrlspeak")
    os.makedirs(config_dir, exist_ok=True)
    return os.path.join(config_dir, "config.json")

def load_config():
    """Load configuration from file or create default."""
    config_path = get_config_path()
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except Exception:
            # If config is corrupted, return default
            pass
    
    # Default configuration
    return {
        "first_run_completed": False,
        "last_run": None,
        "preferred_model": DEFAULT_MODEL,
        "default_model": DEFAULT_MODEL,
    }

def save_config(config):
    """Save configuration to file."""
    config_path = get_config_path()
    try:
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
    except Exception as e:
        print(f"Warning: Could not save configuration: {e}")

def is_first_run():
    """Check if this is the first run of the application."""
    config = load_config()
    return not config.get("first_run_completed", False)

def mark_first_run_complete():
    """Mark the first run as complete."""
    config = load_config()
    config["first_run_completed"] = True
    config["last_run"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_config(config)

def get_preferred_model():
    """Get the preferred model from config, with migration for deprecated models."""
    config = load_config()
    preferred = config.get("preferred_model", DEFAULT_MODEL)

    # One-time switch to the new default for configs that hold the old default.
    # After the switch, a user who picks the old default again keeps it.
    if config.get("default_model") != DEFAULT_MODEL:
        if preferred == PREVIOUS_DEFAULT_MODEL:
            logger.info(f"Switching preferred model from '{preferred}' to new default '{DEFAULT_MODEL}'")
            preferred = DEFAULT_MODEL
            config["preferred_model"] = preferred
        config["default_model"] = DEFAULT_MODEL
        save_config(config)

    # Migration map for deprecated models
    DEPRECATED_MODELS = {
        "nvidia/parakeet-tdt-1.1b": "parakeet",  # Migrate to default parakeet
    }

    # Check if the preferred model is deprecated
    if preferred in DEPRECATED_MODELS:
        new_model = DEPRECATED_MODELS[preferred]
        logger.warning(f"Migrating deprecated model '{preferred}' to '{new_model}'")
        # Update config with new model
        config["preferred_model"] = new_model
        save_config(config)
        return new_model

    return preferred

def set_preferred_model(model_name):
    """Set the preferred model in config."""
    config = load_config()
    config["preferred_model"] = model_name
    save_config(config) 