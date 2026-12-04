"""Command-line entry point for experiment preparation."""

import argparse
from pathlib import Path

from .common import prepare_run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Validate a protocol and save its run manifest")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--run-id", required=True)
    prepare.add_argument("--output-root", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        output = prepare_run(
            args.config, args.output_root, args.run_id,
            source_root=Path(__file__).resolve().parents[1],
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")
    print(f"Prepared run: {output}")
    print("Saved config.json, environment.json, manifest.json. No experiments executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
