import json
from functools import cache
from pathlib import Path


LaunchConfig = tuple[int, int, int, int, int]
CONFIG_FIELDS = ("block_m", "block_n", "block_k", "num_warps", "num_stages")
REPORT_VERSION = 1

# Block M, block N, block K, warps, pipeline stages.
DEFAULT_CONFIG: LaunchConfig = (32, 64, 32, 4, 3)
TUNING_CONFIGS: tuple[LaunchConfig, ...] = (
    DEFAULT_CONFIG,
    (16, 64, 32, 4, 3),
    (32, 32, 32, 4, 3),
    (32, 64, 64, 4, 3),
    (32, 64, 64, 4, 2),
    (32, 128, 64, 4, 3),
    (64, 64, 64, 4, 3),
    (64, 128, 64, 4, 3),
    (64, 128, 64, 8, 3),
)


@cache
def load_tuning_report(path: Path):
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["schema_version"] != REPORT_VERSION or report["parameters"]["verify_only"]:
            raise ValueError("expected a timed W4A16 benchmark report")
        configs: dict[tuple[int, int, int], LaunchConfig] = {}
        for case in report["cases"]:
            if case["status"] == "ok":
                selected = tuple(case["selected_config"][key] for key in CONFIG_FIELDS)
                config_index = TUNING_CONFIGS.index(selected)
                configs[case["m"], case["n"], case["k"]] = TUNING_CONFIGS[config_index]
        return report["environment"], configs
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot load W4A16 tuning report {path}: {error}") from error
