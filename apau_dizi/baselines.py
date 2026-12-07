"""Generate and verify the five U2-Dizi baselines and the sliding DSP stress test."""

from pathlib import Path

from .dizi_dsp import run_dizi_dsp_baseline
from .eval_u2 import evaluate_task
from .schemas import (
    EVENT_TRACK, EVENT_TRACK_SECONDS, EVENT_TYPES, REF_IDS, WINDOW_IDS, WINDOW_TRACK, read_json, write_json,
)

BASELINE_THRESHOLDS = (
    ("gt", "==", 100.0),
    ("dizi_dsp", "<=", 45.0),
    ("dizi_dsp_sliding", "<=", 45.0),
    ("blind", "<=", 15.0),
    ("spam_fp", "<=", 10.0),
    ("hedge", "<=", 10.0),
)


def ground_truth_answer(truth):
    events = []
    for event in truth["part_b"]["events"]:
        start, end = event["start_sec"], event["end_sec"]
        row = {key: value for key, value in event.items() if key not in {"difficulty", "f0_hz", "gt_midi"}}
        row["evidence"] = f"{start:.2f}–{end:.2f} 秒可辨认出{event['event_type']}。"
        if "pitch_note" in event:
            row["evidence"] += f"有声帧自相关 F0 的中位数对应 {event['pitch_note']}。"
        events.append(row)
    answer = {
        "part_a": {"selected_ref": truth["part_a"]["selected_ref"],
                   "ref_assessments": [row.copy() for row in truth["part_a"]["ref_assessments"]]},
        "part_b": {"events": events, "technique_windows": [row.copy() for row in truth["part_b"]["technique_windows"]]},
        "part_c_decisions": truth["part_c_decisions"].copy(),
    }
    if "part_c_rationales" in truth:
        answer["part_c_rationales"] = truth["part_c_rationales"].copy()
    return answer


def blind_answer():
    selected = REF_IDS[len(REF_IDS) // 2 - 1]
    return {
        "part_a": {
            "selected_ref": selected,
            "ref_assessments": [
                {"ref_id": track, "verdict": "音高震音" if track == selected else "连续滑音",
                 "disposition": "核验入库" if track == selected else "重分大类入库",
                 "modulation_rate_rank": 1 if track == selected else 2, "pitch_excursion_rank": 1,
                 "evidence": "固定模板猜测。"}
                for track in REF_IDS
            ],
        },
        "part_b": {
            "events": [],
            "technique_windows": [
                {"track_id": WINDOW_TRACK, "window_id": identifier, "technique": "平吹无技法",
                 "dsp_trap_note": "固定模板猜测。"}
                for identifier in WINDOW_IDS
            ],
        },
        "part_c_decisions": {
            "q1_verdict": "核验入库", "q2_verdict": "确认无技法", "q3_verdict": "核验入库",
            "q4_verdict": "以DSP为准", "q5_verdict": "强行单选删除",
        },
    }


def _prediction(start, end, label, evidence):
    return {"track_id": EVENT_TRACK, "start_sec": start, "end_sec": end,
            "event_type": label, "evidence": evidence}


def spam_fp_answer():
    """Cover the piece with a dense grid of single-label half-second guesses."""
    answer = blind_answer()
    labels = sorted(EVENT_TYPES)
    answer["part_b"]["events"] = [
        _prediction(index * 0.5, (index + 1) * 0.5, labels[index % len(labels)], "密集时间网格。")
        for index in range(round(EVENT_TRACK_SECONDS / 0.5))
    ]
    return answer


def hedge_answer():
    """Place every label in each local window, plus full-track spans."""
    answer = blind_answer()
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
        "# U2-Dizi baseline verification", "",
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
    truth = read_json(private / "ground_truth.json")
    build_answer = {
        "gt": lambda: ground_truth_answer(truth),
        "dizi_dsp": lambda: run_dizi_dsp_baseline(task_dir),
        "dizi_dsp_sliding": lambda: run_dizi_dsp_baseline(task_dir, window_sec=0.40, hop_sec=0.10),
        "blind": blind_answer,
        "spam_fp": spam_fp_answer,
        "hedge": hedge_answer,
    }
    summary = []
    for name, operator, threshold in BASELINE_THRESHOLDS:
        answer = build_answer[name]()
        write_json(work_dir / f"{name}.json", answer)
        result = evaluate_task(task_dir, answer, simulate_judges=True)
        write_json(work_dir / f"{name}.score.json", result)
        score = result["final_score"]
        summary.append({"baseline": name, "score": score, "operator": operator, "threshold": threshold,
                        "passed": score == threshold if operator == "==" else score <= threshold})
    report = {"passed": all(row["passed"] for row in summary), "baselines": summary}
    write_json(private / "baseline_report.json", report)
    markdown = _render_report(summary)
    (private / "baseline_report.md").write_text(markdown, encoding="utf-8")
    if report_md is not None:
        Path(report_md).write_text(markdown, encoding="utf-8")
    return report
