"""Configuration check shared by the experiment entry points."""

import argparse
from pathlib import Path

from src.utils import DEFAULT_CONFIG, PROJECT_ROOT, load_config


def experiment_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--check", action="store_true", help="check the project configuration")
    return parser


def checked_config(parser: argparse.ArgumentParser, config_path: Path) -> dict:
    try:
        config = load_config(config_path)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    paths = config.get("paths")
    if not isinstance(paths, dict):
        parser.error("The configuration must contain a paths mapping.")
    for key in ("data", "tables", "figures", "examples", "logs"):
        directory = paths.get(key)
        if not isinstance(directory, str) or not directory:
            parser.error(f"paths.{key} must be a directory path.")
        path = PROJECT_ROOT / directory
        if not path.is_dir():
            parser.error(f"paths.{key} does not point to an existing directory: {path}")
    return config


def check_experiment(description: str) -> None:
    parser = experiment_parser(description)
    args = parser.parse_args()
    if not args.check:
        parser.error("This stage is a scaffold. Use --check to validate its configuration.")
    checked_config(parser, args.config)
    print(f"{description}: configuration and directories OK ({args.config.resolve()})")
