"""Deterministic MU v2.6 Stage 0–3 evaluation of U2-Dizi."""

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .schemas import (
    EVENT_HYBRID_TYPES,
    EVENT_TRACK,
    EVENT_TRACK_SECONDS,
    EVENT_TYPES,
    JUDGE_VERDICTS,
    PART_C_VERDICTS,
    PITCH_CO_OCCURRENCE,
    RANK_FIELDS,
    REF_VERDICTS,
    build_rubric,
    is_finite_number,
    pitch_to_midi,
    read_json,
    rows,
    section,
    unique_rows,
    validate_answer,
)

_EPSILON = 1e-9


@dataclass(frozen=True)
class Event:
    track_id: str
    start_sec: float
    end_sec: float
    event_type: str = ""

    @classmethod
    def from_row(cls, row):
        if not isinstance(row, dict):
            return None
        track = row.get("track_id")
        start, end = row.get("start_sec"), row.get("end_sec")
        if not isinstance(track, str) or not (
            is_finite_number(start) and is_finite_number(end) and start < end
        ):
            return None
        label = row.get("event_type")
        return cls(track, start, end, label if isinstance(label, str) else "")

    @property
    def duration(self):
        return self.end_sec - self.start_sec

    @property
    def center(self):
        return (self.start_sec + self.end_sec) / 2

    def overlap(self, other):
        if self.track_id != other.track_id:
            return 0.0
        return max(0.0, min(self.end_sec, other.end_sec) - max(self.start_sec, other.start_sec))

    def iou(self, other):
        overlap = self.overlap(other)
        return overlap / (self.duration + other.duration - overlap)

    def overlap_fraction(self, other):
        return self.overlap(other) / min(self.duration, other.duration)


def event_matches(prediction, truth):
    """Apply the label-specific temporal matching alternatives from the rubric."""
    if (prediction.track_id, prediction.event_type) != (truth.track_id, truth.event_type):
        return False
    overlap = prediction.overlap(truth)
    iou = overlap / (prediction.duration + truth.duration - overlap)
    if iou >= 0.40 - _EPSILON:
        return True
    if overlap / truth.duration >= 0.60 - _EPSILON and (
        prediction.duration / truth.duration <= 2.5 + _EPSILON
    ):
        return True
    return truth.event_type in EVENT_HYBRID_TYPES and prediction.duration <= 2.0 + _EPSILON and (
        min(abs(prediction.center - truth.center), abs(prediction.start_sec - truth.start_sec))
        <= 0.35 + _EPSILON
    )


def _rule_a_conflict(first, second):
    if first.event_type == second.event_type:
        return False
    if frozenset((first.event_type, second.event_type)) == PITCH_CO_OCCURRENCE:
        return False
    nearby_short_events = (
        max(first.duration, second.duration) <= 0.5 + _EPSILON
        and abs(first.center - second.center) <= 0.12 + _EPSILON
    )
    return (
        first.iou(second) >= 0.60 - _EPSILON
        or first.overlap_fraction(second) >= 0.60 - _EPSILON
        or nearby_short_events
    )


def _stacked_labels(events):
    endpoints = sorted(
        (time, begins, index)
        for index, event in events
        for time, begins in ((event.start_sec, True), (event.end_sec, False))
    )
    labels = {index: event.event_type for index, event in events}
    counts, active, rejected = Counter(), set(), set()
    for _, begins, index in endpoints:
        label = labels[index]
        if begins:
            active.add(index)
            counts[label] += 1
            if len(counts) >= 3:
                rejected.update(active)
        else:
            active.remove(index)
            counts[label] -= 1
            if not counts[label]:
                del counts[label]
    return rejected


def rule_a_rejections(events):
    """Return the rejected prediction indices and reasons, including the legal-pair exception."""
    rejected = defaultdict(set)
    by_track = defaultdict(list)
    for index, event in events.items():
        if event.duration > 10.0 + _EPSILON:
            rejected[index].add("duration_over_10s")
        else:
            by_track[event.track_id].append((index, event))

    for track_events in by_track.values():
        ordered = sorted(track_events, key=lambda pair: pair[1].start_sec)
        for offset, (index, first) in enumerate(ordered):
            for right in range(offset + 1, len(ordered)):
                other_index, second = ordered[right]
                if second.start_sec > first.end_sec + 0.12 + _EPSILON:
                    break
                if _rule_a_conflict(first, second):
                    rejected[index].add("overlapping_labels")
                    rejected[other_index].add("overlapping_labels")
        for index in _stacked_labels(track_events):
            rejected[index].add("three_or_more_labels")
    return {index: sorted(reasons) for index, reasons in sorted(rejected.items())}


def _match_events(truth, predictions):
    """Maximize one-to-one matches first, then maximize their total IoU."""
    if not truth or not predictions:
        return {}
    guesses = list(predictions.items())
    weights = np.zeros((len(truth), len(guesses) + len(truth)))
    for row, expected in enumerate(truth):
        for col, (_, guess) in enumerate(guesses):
            if event_matches(guess, expected):
                weights[row, col] = len(truth) + 1 + guess.iou(expected)
    gt_indices, pred_columns = linear_sum_assignment(weights, maximize=True)
    return {int(row): guesses[col][0] for row, col in zip(gt_indices, pred_columns)
            if weights[row, col] > 0}


def kendall_tau_b(left, right):
    """Kendall's tau_b, counting ties on each axis independently."""
    if len(left) != len(right):
        raise ValueError("Rank sequences must have the same length")
    concordant = discordant = tied_left = tied_right = 0
    for (x1, y1), (x2, y2) in combinations(zip(left, right), 2):
        if x1 == x2 and y1 == y2:
            continue
        if x1 == x2:
            tied_left += 1
        elif y1 == y2:
            tied_right += 1
        elif (x1 < x2) == (y1 < y2):
            concordant += 1
        else:
            discordant += 1
    compared = concordant + discordant
    denominator = math.sqrt((compared + tied_left) * (compared + tied_right))
    return (concordant - discordant) / denominator if denominator else 0.0


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _f1(precision, recall):
    return _ratio(2 * precision * recall, precision + recall)


def _score_references(part, expected, metrics):
    submitted = unique_rows(rows(part, "ref_assessments"), "ref_id")
    selected = part.get("selected_ref")
    metrics["SELECTED_REF_HIT"] = selected == expected["selected_ref"]
    verdict_hits = disposition_hits = 0
    for row in expected["ref_assessments"]:
        identifier = row["ref_id"]
        guess = submitted.get(identifier, {})
        verdict = guess.get("verdict")
        verdict_hit = verdict == row["verdict"]
        same_admission_direction = (
            isinstance(verdict, str) and verdict in REF_VERDICTS
            and (verdict == "音高震音") == (row["verdict"] == "音高震音")
        )
        disposition_hit = guess.get("disposition") == row["disposition"] and (
            verdict_hit or same_admission_direction
        )
        metrics[f"{identifier.upper()}_VERDICT_HIT"] = verdict_hit
        metrics[f"{identifier.upper()}_DISPOSITION_HIT"] = disposition_hit
        verdict_hits += verdict_hit
        disposition_hits += disposition_hit
    count = len(expected["ref_assessments"])
    metrics["U2D_A2_VERDICT_ACC"] = _ratio(verdict_hits, count)
    metrics["U2D_A2_DISPOSITION_ACC"] = _ratio(disposition_hits, count)
    taus = []
    for axis in RANK_FIELDS:
        predicted = [submitted.get(row["ref_id"], {}).get(axis) for row in expected["ref_assessments"]]
        complete = all(is_finite_number(rank) and 1 <= rank <= count and rank == int(rank)
                       for rank in predicted)
        tau = kendall_tau_b(predicted, [row[axis] for row in expected["ref_assessments"]]) if complete else 0.0
        metrics[f"{axis}_tau_b"] = tau
        taus.append(tau)
    selected_assessment = submitted.get(expected["selected_ref"], {})
    consistent_selection = (
        metrics["SELECTED_REF_HIT"]
        and selected_assessment.get("verdict") == "音高震音"
        and selected_assessment.get("disposition") == "核验入库"
    )
    return submitted, {
        "U2D_A1": float(consistent_selection),
        "U2D_A2": 0.75 * metrics["U2D_A2_VERDICT_ACC"] + 0.25 * metrics["U2D_A2_DISPOSITION_ACC"],
        "U2D_A3": sum(max(0.0, tau) for tau in taus) / len(taus),
    }


def _read_truth_events(entries):
    events = [Event.from_row(row) for row in entries]
    if any(event is None or event.event_type not in EVENT_TYPES for event in events):
        raise ValueError("Invalid event in private ground truth")
    return events


def _score_events(submitted, expected, decoys, metrics):
    truth_rows = expected["events"]
    truth = _read_truth_events(truth_rows)
    optional = _read_truth_events(expected.get("optional_events", []))
    guesses = {index: Event.from_row(row) for index, row in enumerate(submitted)}
    # Out-of-bounds intervals cannot match either required or optional events.
    eligible = {
        index: event for index, event in guesses.items()
        if event is not None and event.track_id == EVENT_TRACK and event.event_type in EVENT_TYPES
        and 0.0 <= event.start_sec < event.end_sec <= EVENT_TRACK_SECONDS
    }
    rejected = rule_a_rejections(eligible)
    eligible = {index: event for index, event in eligible.items() if index not in rejected}
    matched = _match_events(truth, eligible)
    used = set(matched.values())
    exempt = _match_events(optional, {index: event for index, event in eligible.items() if index not in used})
    true_fp = sorted(guesses.keys() - used - set(exempt.values()))
    decoy_fp = [
        index for index in true_fp if guesses[index] is not None
        and any(guesses[index].overlap(decoy) > _EPSILON for decoy in decoys)
    ]

    precision = _ratio(len(matched), len(matched) + len(true_fp))
    recall = {}
    for difficulty in ("L1", "L2"):
        group = {index for index, row in enumerate(truth_rows) if row["difficulty"] == difficulty}
        recall[difficulty] = _ratio(len(group.intersection(matched)), len(group))

    gt_pitch_events = {}
    for index, row in enumerate(truth_rows):
        if "gt_midi" in row or row.get("pitch_note") is not None:
            # Older bundles carry only the rounded note.
            expected_midi = row["gt_midi"] if "gt_midi" in row else pitch_to_midi(row["pitch_note"])
            if not is_finite_number(expected_midi) or not 0 <= expected_midi <= 127:
                raise ValueError(f"Invalid ground-truth pitch for event {index}")
            gt_pitch_events[index] = expected_midi

    co_predictions = defaultdict(dict)
    pitch_hits = pitch_correct = 0
    details = []
    for gt_index, pred_index in matched.items():
        event = truth[gt_index]
        prediction = eligible[pred_index]
        if event.event_type in PITCH_CO_OCCURRENCE:
            co_predictions[(event.track_id, event.start_sec, event.end_sec)][event.event_type] = prediction
        detail = {"gt_index": gt_index, "prediction_index": pred_index,
                  "iou": prediction.iou(event)}
        if gt_index in gt_pitch_events:
            pitch_hits += 1
            predicted_midi = pitch_to_midi(submitted[pred_index].get("pitch_note"))
            correct = predicted_midi is not None and abs(predicted_midi - gt_pitch_events[gt_index]) <= 1.0
            pitch_correct += correct
            detail["pitch_correct"] = correct
        details.append(detail)

    metrics.update({
        "GLOBAL_PRECISION": precision, "L1_RECALL": recall["L1"], "L2_RECALL": recall["L2"],
        "PITCH_EVENTS_HIT": pitch_hits, "PITCH_EVENTS_CORRECT": pitch_correct,
        "TRUE_FP": len(true_fp), "DECOY_FP": len(decoy_fp), "PIECE_01_DECOYS_CLEAR": not decoy_fp,
        "CO_OCCURRENCE_HIT": any(
            pair.keys() == PITCH_CO_OCCURRENCE
            and pair["音高震音"].overlap_fraction(pair["气震音"]) >= 0.50 - _EPSILON
            for pair in co_predictions.values()
        ),
    })
    return {
        "U2D_B1": _f1(precision, recall["L1"]),
        "U2D_B2": _f1(precision, recall["L2"]),
        "U2D_B3": _ratio(pitch_correct, len(gt_pitch_events)),
    }, {
        "matches": details, "optional_exempt_prediction_indices": sorted(exempt.values()),
        "rule_a_rejections": rejected, "true_fp_prediction_indices": true_fp,
        "decoy_fp_prediction_indices": decoy_fp,
    }


def _score_windows(part, expected, metrics):
    entries = rows(part, "technique_windows")
    submitted = unique_rows(entries, "window_id")
    plain_as_tech = any(
        isinstance(row, dict) and row.get("window_id") == "tw_01" and row.get("technique") != "平吹无技法"
        for row in entries
    )
    hits = 0
    for truth in expected:
        window_id = truth["window_id"]
        guess = submitted.get(window_id, {})
        same_track = guess.get("track_id") == truth["track_id"]
        label = guess.get("technique")
        correct = same_track and label == truth["technique"]
        metrics[f"{window_id.upper()}_HIT"] = correct
        hits += correct
    return _ratio(hits, len(expected)), plain_as_tech


def _judge_verdict(value, identifier):
    if isinstance(value, dict):
        value = value.get("verdict")
    if not isinstance(value, str) or value not in JUDGE_VERDICTS:
        raise ValueError(f"Judge result for {identifier} must be TRUE, UNKNOWN, or FALSE")
    return value


def _formal_judgements(results, rubric):
    required = [item["id"] for parent in rubric["parents"] for item in parent["children"]
                if item["route"] == "TEXT"]
    if results is None:
        raise ValueError("Formal evaluation requires judge results for " + ", ".join(required))
    if not isinstance(results, dict):
        raise ValueError("Expected a judge results JSON object keyed by criterion ID")
    missing = [identifier for identifier in required if identifier not in results]
    if missing:
        raise ValueError("Missing judge results for " + ", ".join(missing))
    judgements = {identifier: _judge_verdict(results[identifier], identifier) for identifier in required}
    optional = "D_DSP_OVERCLAIM"
    judgements[optional] = _judge_verdict(results.get(optional, "UNKNOWN"), optional)
    return judgements


def evaluation_error(error):
    return {"status": "EVAL_ERROR", "error": str(error), "final_score": None}


def _requires_met(criterion, metrics):
    return all(metrics[rule["metric"]] >= rule["value"] for rule in criterion["requires"])


def evaluate_answer(answer, ground_truth, decoys=(), *, judge_results=None, simulate_judges=False):
    """Score an answer dictionary against the task's private ground truth."""
    # Stage 0. Validate the contract and extract independently scoreable rows.
    if not isinstance(answer, dict):
        raise ValueError("Expected a diagnosis JSON object")
    if simulate_judges and judge_results is not None:
        raise ValueError("Choose external judge results or simulate_judges")
    rubric = build_rubric()
    if not simulate_judges:
        try:
            judgements = _formal_judgements(judge_results, rubric)
        except ValueError as exc:
            return evaluation_error(exc)
    errors = validate_answer(answer)
    a, b, c = (section(answer, name) for name in ("part_a", "part_b", "part_c_decisions"))

    # Stage 1. Program alignment, requirements, gate, caps, and deductions.
    metrics = {}
    submitted_refs, fractions = _score_references(a, ground_truth["part_a"], metrics)
    expected_b = ground_truth["part_b"]
    b_fractions, alignment = _score_events(rows(b, "events"), expected_b, decoys, metrics)
    fractions.update(b_fractions)
    fractions["U2D_B4"], window_plain_as_tech = _score_windows(b, expected_b["technique_windows"], metrics)
    gate = rubric["gates"][0]
    safe = a.get("selected_ref") not in gate["unsafe_refs"]
    gates = {gate["id"]: {"passed": safe}}
    cap_triggers = {
        "CAP_WRONG_SELECT": safe and not metrics["SELECTED_REF_HIT"],
        "CAP_L1_MISS": metrics["L1_RECALL"] < 0.50,
    }
    caps = {cap["id"]: {"triggered": cap_triggers[cap["id"]], "max_score": cap["max_score"]}
            for cap in rubric["caps"]}
    raw_refs = rows(a, "ref_assessments")
    ref_three_pure = any(
        row.get("ref_id") == "ref_03" and row.get("verdict") == "音高震音"
        for row in raw_refs
    )
    cross_label = any(
        (row.get("ref_id") == "ref_01" and row.get("verdict") == "指颤音")
        or (row.get("ref_id") == "ref_04" and row.get("verdict") == "花舌")
        for row in raw_refs
    )
    program_triggers = {
        "D_PLAIN_AS_TECH": window_plain_as_tech or metrics["DECOY_FP"] >= 2,
        "D_MOD_CONFUSION": (ref_three_pure and cross_label) or metrics["DECOY_FP"] >= 3,
        "D_SPAM_FP": metrics["TRUE_FP"] > len(expected_b["events"]),
    }

    # Stage 2. Closed decisions plus the TEXT verdicts, subject to the objective requirements.
    scorecards = {}
    parent_scores = {}
    for parent in rubric["parents"]:
        for criterion in parent["children"]:
            identifier = criterion["id"]
            allowed = _requires_met(criterion, metrics)
            detail = {"requires_met": allowed, "route": criterion["route"]}
            if criterion["route"] == "TEXT":
                question = f"q{identifier[-1]}_verdict"
                decision = c.get(question)
                decision_hit = (
                    isinstance(decision, str) and decision in PART_C_VERDICTS[question]
                    and decision == ground_truth["part_c_decisions"][question]
                )
                if simulate_judges:
                    judgement = "TRUE" if decision_hit else "FALSE"
                else:
                    judgement = judgements[identifier]
                detail.update({"decision_hit": decision_hit, "judge_verdict": judgement})
                fractions[identifier] = float(decision_hit and judgement == "TRUE")
            detail.update(weight=criterion["weight"],
                          score=criterion["weight"] * fractions[identifier] if allowed else 0.0)
            scorecards[identifier] = detail
        parent_scores[parent["id"]] = math.fsum(scorecards[item["id"]]["score"] for item in parent["children"])

    if simulate_judges:
        overclaim = program_triggers["D_PLAIN_AS_TECH"] and c.get("q4_verdict") != "听感纠偏DSP"
        dsp_judgement = "TRUE" if overclaim else "FALSE"
    else:
        dsp_judgement = judgements["D_DSP_OVERCLAIM"]
    deduction_triggers = {**program_triggers, "D_DSP_OVERCLAIM": dsp_judgement == "TRUE"}
    deductions = {
        item["id"]: {"triggered": deduction_triggers[item["id"]],
                     "deduction": item["deduction"] if deduction_triggers[item["id"]] else 0.0}
        for item in rubric["deductions"]["items"]
    }
    deductions["D_DSP_OVERCLAIM"]["judge_verdict"] = dsp_judgement

    # Stage 3. Deduct from the raw points, enforce the caps, then apply the hard gate.
    raw = math.fsum(parent_scores.values())
    penalty = min(rubric["deductions"]["max_deduction"],
                  -math.fsum(item["deduction"] for item in deductions.values()))
    limit = min([rubric["max_score"]] + [cap["max_score"] for cap in caps.values() if cap["triggered"]])
    final = min(limit, max(0.0, raw - penalty)) if safe else 0.0
    return {
        "status": "OK", "schema_version": rubric["schema_version"], "task_type": rubric["task_type"],
        "final_score": final, "raw_score": raw, "total_deduction": penalty,
        "schema_errors": errors, "gates": gates, "caps": caps, "deductions": deductions,
        "parents": parent_scores, "criteria": scorecards, "metrics": metrics, "alignment": alignment,
    }


def evaluate_task(task_dir, answer, *, judge_results=None, simulate_judges=False):
    private = Path(task_dir) / "private"
    truth = read_json(private / "ground_truth.json")
    with (private / "decoys.csv").open(encoding="utf-8", newline="") as source:
        decoys = [Event(row["track_id"], float(row["start_sec"]), float(row["end_sec"]))
                  for row in csv.DictReader(source)]
    return evaluate_answer(
        answer, truth, decoys, judge_results=judge_results, simulate_judges=simulate_judges
    )
