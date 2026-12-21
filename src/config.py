"""Load repository paths from config.yaml."""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def _resolve(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def load_config(path=CONFIG_PATH):
    with Path(path).open(encoding="utf-8") as source:
        config = yaml.safe_load(source) or {}
    paths = config.get("paths")
    if not isinstance(paths, dict):
        raise ValueError(f"{path} must define a 'paths' mapping")
    required = ("model", "course_data", "course_zip", "stage3_data", "results")
    missing = [key for key in required if not paths.get(key)]
    if missing:
        raise ValueError(f"{path} missing required paths: {', '.join(missing)}")
    return config


CONFIG = load_config()
PATH_CONFIG = CONFIG["paths"]
MODEL = _resolve(PATH_CONFIG["model"])
COURSE_DATA = _resolve(PATH_CONFIG["course_data"])
COURSE_ZIP = _resolve(PATH_CONFIG["course_zip"])
STAGE3_DATA = _resolve(PATH_CONFIG["stage3_data"])
RESULTS_DIR = _resolve(PATH_CONFIG["results"])
RECHECK_F_RUN = _resolve(
    PATH_CONFIG.get("recheck_f_run")
    or Path(PATH_CONFIG["results"]) / "stage3-F-20261218-223641"
)
TRAIN_DIR = COURSE_DATA / "train"
BENCHMARK = COURSE_DATA / "benchmark"
