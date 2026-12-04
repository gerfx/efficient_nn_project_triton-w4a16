"""Command-line preparation, execution, inspection and export of experiments."""

import argparse
import json
from pathlib import Path

from .common import load_config, prepare_run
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
    check.add_argument("--stages", nargs="+", choices=STAGE_NAMES)
    check.add_argument("--no-plots", action="store_true")
    bundle = commands.add_parser("bundle", help="Create a source archive without Git history")
    bundle.add_argument("--output", type=Path, required=True)
    launch = commands.add_parser("launch", help="Check, execute and archive, including diagnostics on failure")
    launch.add_argument("--config", type=Path, required=True)
    launch.add_argument("--run-id", required=True)
    launch.add_argument("--output-root", type=Path, default=Path("results"))
    launch.add_argument("--stages", nargs="+", choices=STAGE_NAMES)
    launch.add_argument("--resume", action="store_true")
    launch.add_argument("--local-files-only", action="store_true")
    launch.add_argument("--max-new-ppl-windows", type=int)
    launch.add_argument("--no-plots", action="store_true")
    launch.add_argument("--smoke-run", type=Path)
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
            from .preflight import check_environment
            from .workflow import planned_stages

            stages = args.stages or (planned_stages(config) if args.gpu else ["data"])
            output = check_environment(config, stages=stages, gpu=args.gpu, plots=not args.no_plots)
            print(json.dumps(output, indent=2))
            return 0 if output["status"] == "passed" else 1
        elif args.command == "bundle":
            from .bundle import build_bundle
            print(build_bundle(ROOT, args.output))
        elif args.command == "launch":
            from .launch import launch_run
            result = launch_run(
                args.config, args.output_root, args.run_id, stages=args.stages, resume=args.resume,
                local_files_only=args.local_files_only, max_new_ppl_windows=args.max_new_ppl_windows,
                plots=not args.no_plots, smoke_run=args.smoke_run,
            )
            print(json.dumps(result, indent=2))
            return result["exit_code"]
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
