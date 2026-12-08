"""Command-line interface for building, evaluating, and auditing U2-Dizi."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

from .audio_ops import check_task_audio
from .baselines import run_all_baselines
from .build_u2_task import build_task
from .eval_u2 import evaluate_task, evaluation_error
from .fetch_cbf import fetch_assets
from .schemas import build_rubric, load_answer, read_json, write_json
from .u2_spec import CBF, CTIS, ERHU

_DEFAULT_SOURCE = Path("staging_cbf")
_DEFAULT_CTIS = Path("staging_ctis")
_DEFAULT_ERHU = Path("staging_erhupt")
_DEFAULT_TASK = Path("u2_dizi_qa")


def _build(args):
    audio = build_task(args.source_root, args.task_dir, ctis_root=args.ctis_root, erhu_root=args.erhu_root)
    print(f"Built {args.task_dir} with {len(audio['tracks'])} WAVs, {audio['total_duration_sec']:.2f} s total.")
    print("Part A masking AUCs " + ", ".join(f"{name}={value:.3f}" for name, value in audio["masking_auc"].items()))
    print(f"Scene 01 minimum required-event LBR {audio['scene_01_min_local_lbr_db']:+.3f} dB")
    return 0


def _check(args):
    report = check_task_audio(args.task_dir)
    for name, track in report["tracks"].items():
        peak = track["peak_dbfs"]
        rms = track["rms_dbfs"]
        peak_text = f"{peak:.2f}" if peak is not None else "n/a"
        rms_text = f"{rms:.2f}" if rms is not None else "n/a"
        print(f"{name:>12}  {track['duration_sec']:6.2f} s  {track['sample_rate']} Hz  "
              f"{track['channels']} ch  {track['subtype']}  RMS {rms_text}  peak {peak_text} dBFS")
    for error in report["errors"]:
        print(error, file=sys.stderr)
    print(f"{'PASS' if report['ok'] else 'FAIL'}  {report['total_duration_sec']:.2f} s total")
    return 0 if report["ok"] else 1


def _eval(args):
    try:
        judges = read_json(args.judge_results) if args.judge_results else None
        answer = load_answer(args.answer)
        result = evaluate_task(args.task_dir, answer, judge_results=judges, simulate_judges=args.simulate_judges)
    except (OSError, ValueError) as exc:
        result = evaluation_error(exc)
    _output(result, args.output)
    return 2 if result["status"] == "EVAL_ERROR" else 0


def _verify(args):
    report = run_all_baselines(args.task_dir, args.work_dir, args.report_md)
    for row in report["baselines"]:
        status = "PASS" if row["passed"] else "FAIL"
        print(f"{row['baseline']:>8}  {row['score']}  ({row['operator']} {row['threshold']})  {status}")
    return 0 if report["passed"] else 1


def _output(data, path):
    if path:
        write_json(path, data)
    else:
        print(json.dumps(data, indent=2, allow_nan=False))
    return 0


def _dump(args):
    return _output(build_rubric(), args.output)


def _fetch(args):
    verified = fetch_assets(
        args.source_root, ctis_root=args.ctis_root, erhu_root=args.erhu_root,
        archives={CBF: args.cbf_archive, CTIS: args.ctis_archive, ERHU: args.erhu_archive},
        verify_only=args.verify_only,
    )
    for corpus, paths in verified.items():
        print(f"Verified {len(paths)} {corpus} archive members.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="apau_dizi", description="APAU U2-Dizi benchmark")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build-task", help="build the task from the three staged studio corpora")
    build.add_argument("--source-root", type=Path, default=_DEFAULT_SOURCE)
    build.add_argument("--ctis-root", type=Path, default=_DEFAULT_CTIS)
    build.add_argument("--erhu-root", type=Path, default=_DEFAULT_ERHU)
    build.add_argument("--task-dir", type=Path, default=_DEFAULT_TASK)
    build.set_defaults(action=_build)

    check = commands.add_parser("check-audio", help="verify the eight task WAVs")
    check.add_argument("task_dir", type=Path)
    check.set_defaults(action=_check)

    evaluate = commands.add_parser("eval-u2", help="score a JSON or Markdown diagnosis")
    evaluate.add_argument("--task-dir", type=Path, default=_DEFAULT_TASK)
    evaluate.add_argument("--answer", type=Path, required=True)
    evaluate.add_argument("--output", type=Path)
    judge_mode = evaluate.add_mutually_exclusive_group()
    judge_mode.add_argument("--judge-results", type=Path, help="formal verdicts for all five Part C criteria")
    judge_mode.add_argument("--simulate-judges", action="store_true", help="use offline closed-decision proxies")
    evaluate.set_defaults(action=_eval)

    verify = commands.add_parser("verify-baselines", help="check the seven v2.1 baseline thresholds")
    verify.add_argument("--task-dir", type=Path, default=_DEFAULT_TASK)
    verify.add_argument("--work-dir", type=Path, default=Path("work_real_baselines"))
    verify.add_argument("--report-md", type=Path)
    verify.set_defaults(action=_verify)

    dump = commands.add_parser("dump-rubric", help="write the MU v2.6 rubric JSON")
    dump.add_argument("--output", type=Path)
    dump.set_defaults(action=_dump)

    fetch = commands.add_parser("fetch-assets", help="fetch and CRC-check the three corpora's selected ZIP members")
    fetch.add_argument("--source-root", type=Path, default=_DEFAULT_SOURCE)
    fetch.add_argument("--ctis-root", type=Path, default=_DEFAULT_CTIS)
    fetch.add_argument("--erhu-root", type=Path, default=_DEFAULT_ERHU)
    fetch.add_argument("--cbf-archive", type=Path)
    fetch.add_argument("--ctis-archive", type=Path)
    fetch.add_argument("--erhu-archive", type=Path)
    fetch.add_argument("--verify-only", action="store_true", help="check staged CRC32 and size without extracting")
    fetch.set_defaults(action=_fetch)

    args = parser.parse_args(argv)
    try:
        return args.action(args)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 1
