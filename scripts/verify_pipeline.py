#!/usr/bin/env python3
"""Gate 1 black-box verification runner for Humanity's Weakest Soldier."""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import sys
import time
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = PROJECT_ROOT / "tests"

STAGE_MODULES: dict[str, list[str]] = {
    "pre_gate": ["test_scenes", "test_comfy_health"],
    "full": ["test_scenes", "test_comfy_health", "test_media_output"],
}


def _load_test_suite(loader: unittest.TestLoader, mod_name: str) -> unittest.TestSuite:
    short_name = mod_name.removeprefix("tests.")
    test_file = TESTS_DIR / f"{short_name}.py"
    if not test_file.is_file():
        raise FileNotFoundError(f"Test module file not found: {test_file}")
    spec = importlib.util.spec_from_file_location(f"weakest_soldier_tests.{short_name}", test_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {test_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return loader.loadTestsFromModule(module)


def run_modules(module_names: list[str], verbosity: int = 2) -> dict[str, Any]:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.environ.setdefault("WEAKEST_SOLDIER_ROOT", str(PROJECT_ROOT))

    loader = unittest.TestLoader()
    results_by_module: list[dict[str, Any]] = []
    overall_ok = True
    total_run = 0
    total_failures = 0
    total_errors = 0
    total_skipped = 0
    t_start = time.monotonic()

    for mod_name in module_names:
        mod_start = time.monotonic()
        suite = _load_test_suite(loader, mod_name)
        stream = io.StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=verbosity)
        res = runner.run(suite)
        elapsed = round(time.monotonic() - mod_start, 3)

        failures = [
            {"test": str(test), "traceback": tb} for test, tb in res.failures
        ]
        errors = [
            {"test": str(test), "traceback": tb} for test, tb in res.errors
        ]
        skipped = [
            {"test": str(test), "reason": reason} for test, reason in res.skipped
        ]

        mod_ok = res.wasSuccessful()
        if not mod_ok:
            overall_ok = False

        total_run += res.testsRun
        total_failures += len(failures)
        total_errors += len(errors)
        total_skipped += len(skipped)

        results_by_module.append(
            {
                "module": mod_name,
                "passed": mod_ok,
                "tests_run": res.testsRun,
                "failures_count": len(failures),
                "errors_count": len(errors),
                "skipped_count": len(skipped),
                "elapsed_seconds": elapsed,
                "failures": failures,
                "errors": errors,
                "skipped": skipped,
                "output": stream.getvalue(),
            }
        )

    total_elapsed = round(time.monotonic() - t_start, 3)
    return {
        "project_root": str(PROJECT_ROOT),
        "modules_executed": module_names,
        "passed": overall_ok,
        "summary": {
            "tests_run": total_run,
            "failures": total_failures,
            "errors": total_errors,
            "skipped": total_skipped,
            "elapsed_seconds": total_elapsed,
        },
        "modules": results_by_module,
    }


def format_markdown_summary(report: dict[str, Any], stage: str) -> str:
    status = "PASS" if report["passed"] else "FAIL"
    s = report["summary"]
    lines = [
        f"# Pipeline Verification Summary (`{stage}`): {status}",
        "",
        f"- **Tests Run**: {s['tests_run']}",
        f"- **Failures**: {s['failures']}",
        f"- **Errors**: {s['errors']}",
        f"- **Skipped**: {s['skipped']}",
        f"- **Elapsed**: {s['elapsed_seconds']}s",
        "",
        "## Module Breakdown",
        "",
        "| Module | Status | Run | Failures | Errors | Skipped | Elapsed (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for mod in report["modules"]:
        m_status = "PASS" if mod["passed"] else "FAIL"
        lines.append(
            f"| `{mod['module']}` | {m_status} | {mod['tests_run']} | "
            f"{mod['failures_count']} | {mod['errors_count']} | "
            f"{mod['skipped_count']} | {mod['elapsed_seconds']} |"
        )
    for mod in report["modules"]:
        if mod["failures"] or mod["errors"]:
            lines.extend(["", f"### Issues in `{mod['module']}`", ""])
            for item in mod["failures"] + mod["errors"]:
                lines.append(f"- **{item['test']}**:")
                lines.append("```")
                lines.append(item["traceback"].rstrip())
                lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Weakest Soldier ComfyUI pipeline.")
    parser.add_argument(
        "--stage",
        choices=("pre_gate", "full"),
        default="full",
        help="Verification stage: pre_gate (scenes + comfy_health) or full (all 3 test modules).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        help="Optional subset of test module names (e.g., test_comfy_health or tests.test_comfy_health).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON report.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional path to write Markdown summary report.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-module unittest text logs; print only structured JSON summary.",
    )
    args = parser.parse_args(argv)

    modules = list(STAGE_MODULES[args.stage])
    if args.only:
        normalized = [m.removeprefix("tests.").removesuffix(".py") for m in args.only]
        modules = normalized

    report = run_modules(modules, verbosity=1 if args.quiet else 2)

    if not args.quiet:
        for mod in report["modules"]:
            print(f"=== {mod['module']} ===")
            print(mod["output"].rstrip())
            print()

    compact_report = {
        k: v for k, v in report.items() if k != "modules"
    }
    compact_report["modules"] = [
        {k: v for k, v in m.items() if k != "output"} for m in report["modules"]
    ]
    print(json.dumps(compact_report, indent=2))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(compact_report, indent=2) + "\n", encoding="utf-8")

    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(format_markdown_summary(report, args.stage), encoding="utf-8")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
