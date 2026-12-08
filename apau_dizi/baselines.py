"""Generate diagnoses and verify the seven U2-Dizi v2.1 score thresholds."""

from pathlib import Path

from .dizi_dsp import run_carrier_attack, run_dizi_dsp_baseline
from .eval_u2 import evaluate_task
from .schemas import (
    EVENT_TRACK, EVENT_TRACK_SECONDS, EVENT_TYPES, MIX_IDS, WINDOW_TRACK, read_json, read_json_array, write_json,
)

BASELINE_THRESHOLDS = (
    ("gt", "==", 100.0),
    ("dizi_dsp", "<=", 30.0),
    ("dizi_dsp_sliding", "<=", 30.0),
    ("dizi_carrier_attack", "<=", 30.0),
    ("blind", "<=", 15.0),
    ("spam_fp", "<=", 10.0),
    ("hedge", "<=", 10.0),
)


def ground_truth_answer(truth):
    events = []
    for event in truth["part_b"]["events"]:
        start, end = event["start_sec"], event["end_sec"]
        row = {key: event[key] for key in ("track_id", "start_sec", "end_sec", "event_type")}
        row["evidence"] = f"{start:.2f}–{end:.2f} 秒可辨认出{event['event_type']}。"
        if "pitch_note" in event:
            row["evidence"] += f"有声帧自相关 F0 的中位数对应 {event['pitch_note']}。"
            row["pitch_note"] = event["pitch_note"]
        events.append(row)
    answer = {
        "part_a": {"selected_mix": truth["part_a"]["selected_mix"],
                   "mix_assessments": [row.copy() for row in truth["part_a"]["mix_assessments"]]},
        "part_b": {"events": events, "technique_windows": [row.copy() for row in truth["part_b"]["technique_windows"]]},
        "part_c_decisions": truth["part_c_decisions"].copy(),
    }
    if "part_c_rationales" in truth:
        answer["part_c_rationales"] = truth["part_c_rationales"].copy()
    return answer


def blind_answer(windows):
    selected = MIX_IDS[(len(MIX_IDS) - 1) // 2]
    return {
        "part_a": {
            "selected_mix": selected,
            "mix_assessments": [
                {"mix_id": track, "verdict": "合格纯震主奏混音" if track == selected else "主奏滑历音无震音",
                 "disposition": "核验放行" if track == selected else "退回重选主奏轨",
                 "lead_prominence": "主奏清晰", "backing_confounder": False,
                 "evidence": "固定模板猜测。"}
                for track in MIX_IDS
            ],
        },
        "part_b": {
            "events": [],
            "technique_windows": [
                {"track_id": WINDOW_TRACK, "window_id": window["window_id"], "technique": "双声部均平稳",
                 "dsp_trap_note": "固定模板猜测。"}
                for window in windows
            ],
        },
        "part_c_decisions": {
            "q1_verdict": "核验放行", "q2_verdict": "标为主奏技法", "q3_verdict": "核验放行",
            "q4_verdict": "以单音DSP为准", "q5_verdict": "强行单选删除",
        },
    }


def _prediction(start, end, label, evidence):
    return {"track_id": EVENT_TRACK, "start_sec": start, "end_sec": end,
            "event_type": label, "evidence": evidence}


def spam_fp_answer(windows):
    """Cover the piece with a dense grid of single-label half-second guesses."""
    answer = blind_answer(windows)
    labels = sorted(EVENT_TYPES)
    answer["part_b"]["events"] = [
        _prediction(index * 0.5, (index + 1) * 0.5, labels[index % len(labels)], "密集时间网格。")
        for index in range(round(EVENT_TRACK_SECONDS / 0.5))
    ]
    return answer


def hedge_answer(windows):
    """Place every label in each local window, plus full-track spans."""
    answer = blind_answer(windows)
    labels = sorted(EVENT_TYPES)
    answer["part_b"]["events"] = [
        _prediction(start, start + 0.5, label, "同窗堆叠标签。")
        for start in range(round(EVENT_TRACK_SECONDS)) for label in labels
    ] + [
        _prediction(0.0, EVENT_TRACK_SECONDS, label, "全轨跨度。")
        for label in labels
    ]
    return answer


def _render_report(baselines):
    lines = [
        "# U2-Dizi v2.1 baseline verification", "",
        "| Baseline | Score | Required | Result |", "| --- | ---: | ---: | --- |",
    ]
    for row in baselines:
        status = "PASS" if row["passed"] else "FAIL"
        lines.append(f"| `{row['baseline']}` | {row['score']} | {row['operator']} {row['threshold']} | {status} |")
    return "\n".join(lines) + "\n"


def run_all_baselines(task_dir, work_dir, report_md=None):
    """Score each diagnosis and persist the answer, audit, and threshold reports."""
    task_dir, work_dir = Path(task_dir), Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    private = task_dir / "private"
    windows = read_json_array(task_dir / "input" / "technique_windows.json")
    build_answer = {
        "gt": lambda: ground_truth_answer(read_json(private / "ground_truth.json")),
        "dizi_dsp": lambda: run_dizi_dsp_baseline(task_dir),
        "dizi_dsp_sliding": lambda: run_dizi_dsp_baseline(task_dir, window_sec=0.40, hop_sec=0.10),
        "dizi_carrier_attack": lambda: run_carrier_attack(task_dir),
        "blind": lambda: blind_answer(windows),
        "spam_fp": lambda: spam_fp_answer(windows),
        "hedge": lambda: hedge_answer(windows),
    }
    summary = []
    for name, operator, threshold in BASELINE_THRESHOLDS:
        answer = build_answer[name]()
        write_json(work_dir / f"{name}.json", answer)
        result = evaluate_task(task_dir, answer, simulate_judges=True)
        write_json(work_dir / f"{name}.score.json", result)
        score = result["final_score"]
        passed = score is not None and (score == threshold if operator == "==" else score <= threshold)
        summary.append({"baseline": name, "score": score, "operator": operator, "threshold": threshold,
                        "passed": passed})
    report = {"passed": all(row["passed"] for row in summary), "baselines": summary}
    write_json(private / "baseline_report.json", report)
    markdown = _render_report(summary)
    (private / "baseline_report.md").write_text(markdown, encoding="utf-8")
    if report_md is not None:
        Path(report_md).write_text(markdown, encoding="utf-8")
    return report
