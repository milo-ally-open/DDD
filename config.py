from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent


def load_config(path):
    """Load a YAML configuration, resolving its filename from the project root."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve_path(value):
    """Resolve a configured path relative to the project root unless absolute."""
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()
