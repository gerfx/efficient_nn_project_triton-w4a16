"""Command-line preparation, execution, inspection and export of experiments."""

import argparse
import json
from pathlib import Path

from .common import capture_environment, load_config, prepare_run
from .workflow import ROOT, STAGE_NAMES, execute_run, read_run, read_status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Validate a protocol and save its run manifest")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--run-id", required=True)
    prepare.add_argument("--output-root", type=Path, default=Path("results"))
    check = commands.add_parser("check", help="Inspect dependencies and optionally require an A100")
    check.add_argument("--config", type=Path, required=True)
    check.add_argument("--gpu", action="store_true")
    execute = commands.add_parser("execute", help="Run configured stages in isolated processes")
    execute.add_argument("--run-dir", type=Path, required=True)
    execute.add_argument("--stages", nargs="+", choices=STAGE_NAMES)
    execute.add_argument("--resume", action="store_true")
    execute.add_argument("--local-files-only", action="store_true")
    execute.add_argument("--max-new-ppl-windows", type=int)
    for name in ("status", "summarize", "archive"):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", type=Path, required=True)
        if name != "status":
            command.add_argument("--no-plots", action="store_true")
        if name == "archive":
            command.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            output = prepare_run(args.config, args.output_root, args.run_id, source_root=ROOT)
            print(f"Prepared run: {output}\nNo experiments executed.")
        elif args.command == "check":
            config = load_config(args.config)
            environment = capture_environment()
            output = {"profile": config["profile"], "packages": environment["packages"]}
            if args.gpu:
                from .model import a100_environment
                output["gpu"] = a100_environment(config["device"])
            print(json.dumps(output, indent=2))
        elif args.command == "execute":
            state, code = execute_run(
                args.run_dir, stages=args.stages, resume=args.resume,
                local_files_only=args.local_files_only, max_new_ppl_windows=args.max_new_ppl_windows,
            )
            print(f"Run status: {state['status']}")
            return code
        elif args.command == "status":
            config, manifest, _ = read_run(args.run_dir)
            print(json.dumps(read_status(args.run_dir, config, manifest), indent=2))
        else:
            from .summarize import archive_run, summarize_run
            if args.command == "summarize":
                print(json.dumps(summarize_run(args.run_dir, plots=not args.no_plots), indent=2))
            else:
                print(archive_run(args.run_dir, args.output, plots=not args.no_plots))
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"{args.command} failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
