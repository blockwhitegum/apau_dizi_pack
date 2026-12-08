"""Deterministic MU v2.6 Stage 0–3 evaluation of U2-Dizi."""

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from operator import eq, ge, gt, le, lt
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .schemas import (
    EVENT_HYBRID_TYPES,
    EVENT_TRACK,
    EVENT_TRACK_SECONDS,
    EVENT_TYPES,
    JUDGE_VERDICTS,
    MIX_IDS,
    PART_C_VERDICTS,
    PITCH_CO_OCCURRENCE,
    SOLO_WINDOW_LABELS,
    UNSAFE_MIXES,
    VERDICT_DISPOSITION,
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
_SELECT_ERROR = "part_a.selected_mix must be a valid mix_01..mix_06 ID"
_COMPARISONS = {"==": eq, ">=": ge, "<=": le, ">": gt, "<": lt}
_SOLO_FAULTS = frozenset(VERDICT_DISPOSITION) - {"合格纯震主奏混音", "伴奏掩蔽主奏"}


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
        low = max(self.start_sec, other.start_sec)
        high = min(self.end_sec, other.end_sec)
        return high - low if low < high else 0.0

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
    """Return Rule A rejection reasons for the in-bounds predictions."""
    rejected = defaultdict(set)
    by_track_all = defaultdict(list)
    for index, event in events.items():
        by_track_all[event.track_id].append((index, event))
        if event.duration > 10.0 + _EPSILON:
            rejected[index].add("duration_over_10s")

    for track_events in by_track_all.values():
        ordered = sorted((pair for pair in track_events if pair[0] not in rejected),
                         key=lambda pair: pair[1].start_sec)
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
    """Rule B. Maximize one-to-one matches first, then maximize their total IoU."""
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


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _f1(precision, recall):
    return _ratio(2 * precision * recall, precision + recall)


def _score_mixes(entries, selected, expected, metrics):
    submitted = unique_rows(entries, "mix_id")
    metrics["SELECTED_MIX_HIT"] = int(selected == expected["selected_mix"])
    verdict_hits = disposition_hits = prominence_hits = confounder_hits = joint_hits = masked_hits = 0
    for row in expected["mix_assessments"]:
        identifier = row["mix_id"]
        guess = submitted.get(identifier, {})
        verdict = guess.get("verdict")
        verdict_hit = verdict == row["verdict"]
        same_engineering_family = (
            isinstance(verdict, str) and VERDICT_DISPOSITION.get(verdict) == row["disposition"]
        )
        disposition_hit = guess.get("disposition") == row["disposition"] and (
            verdict_hit or same_engineering_family
        )
        prominence_hit = guess.get("lead_prominence") == row["lead_prominence"]
        confounder_hit = guess.get("backing_confounder") is row["backing_confounder"]
        if identifier == expected["selected_mix"]:
            metrics["SELECTED_MIX_CONFOUNDER_HIT"] = int(confounder_hit)
        verdict_hits += verdict_hit
        disposition_hits += disposition_hit
        prominence_hits += prominence_hit
        confounder_hits += confounder_hit
        joint_hits += prominence_hit and confounder_hit
        masked_hits += verdict_hit and verdict == "伴奏掩蔽主奏"
    metrics.update(
        A2_VERDICT_HITS=verdict_hits, A2_DISPOSITION_HITS=disposition_hits,
        A_PROMINENCE_HITS=prominence_hits, A_CONFOUNDER_HITS=confounder_hits,
        A_JOINT_HITS=joint_hits, PART_A_MASKED_HITS=masked_hits,
    )
    selected_assessment = submitted.get(selected, {})
    consistent_selection = (
        metrics["SELECTED_MIX_HIT"]
        and selected_assessment.get("verdict") == "合格纯震主奏混音"
        and selected_assessment.get("disposition") == "核验放行"
        and selected_assessment.get("lead_prominence") == "主奏清晰"
    )
    count = len(MIX_IDS)
    return {
        "U2D_A1": float(consistent_selection),
        "U2D_A2": 0.75 * (verdict_hits / count) + 0.25 * (disposition_hits / count),
        "U2D_A3": 0.5 * (prominence_hits / count) + 0.5 * (confounder_hits / count),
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
    decoy_fp, decoy_zones = set(), set()
    for index in true_fp:
        if guesses[index] is None:
            continue
        for decoy in decoys:
            if guesses[index].overlap(decoy) > 0:
                decoy_fp.add(index)
                decoy_zones.add((decoy.track_id, decoy.start_sec, decoy.end_sec))
    precision = _ratio(len(matched), len(matched) + len(true_fp))
    totals = Counter(row["difficulty"] for row in truth_rows)
    hits = Counter(truth_rows[index]["difficulty"] for index in matched)
    l2_labels = defaultdict(set)
    for event, row in zip(truth, truth_rows):
        if row["difficulty"] == "L2":
            l2_labels[(event.track_id, event.start_sec, event.end_sec)].add(event.event_type)
    co_spans = {span for span, labels in l2_labels.items() if labels == PITCH_CO_OCCURRENCE}

    gt_pitch_events = {}
    for index, row in enumerate(truth_rows):
        if "gt_midi" in row or row.get("pitch_note") is not None:
            expected_midi = row.get("gt_midi", pitch_to_midi(row.get("pitch_note")))
            if not is_finite_number(expected_midi) or not 0 <= expected_midi <= 127:
                raise ValueError(f"Invalid ground-truth pitch for event {index}")
            gt_pitch_events[index] = expected_midi

    co_predictions = defaultdict(dict)
    pitch_hits = pitch_correct = 0
    non_co_hits = 0
    details = []
    for gt_index, pred_index in matched.items():
        event = truth[gt_index]
        prediction = eligible[pred_index]
        span = event.track_id, event.start_sec, event.end_sec
        if span in co_spans:
            co_predictions[span][event.event_type] = prediction
        elif truth_rows[gt_index]["difficulty"] == "L2":
            non_co_hits += 1
        detail = {"gt_index": gt_index, "prediction_index": pred_index,
                  "iou": prediction.iou(event)}
        if gt_index in gt_pitch_events:
            pitch_hits += 1
            predicted_midi = pitch_to_midi(submitted[pred_index].get("pitch_note"))
            correct = predicted_midi is not None and abs(predicted_midi - gt_pitch_events[gt_index]) <= 1.0
            pitch_correct += correct
            detail["pitch_correct"] = correct
        details.append(detail)

    co_hit = int(any(pair.keys() == PITCH_CO_OCCURRENCE
                     and pair["音高震音"].overlap_fraction(pair["气震音"]) >= 0.50 - _EPSILON
                     for pair in co_predictions.values()))
    l1_recall, l2_recall = (_ratio(hits[group], totals[group]) for group in ("L1", "L2"))
    metrics.update(
        GLOBAL_PRECISION=precision, L1_HITS=hits["L1"], L2_HITS=hits["L2"],
        L1_RECALL=l1_recall, L2_RECALL=l2_recall,
        L2_PHYS_HITS=non_co_hits + co_hit, L2_NON_COOCCUR_HITS=non_co_hits,
        CO_OCCURRENCE_HIT=co_hit, PITCH_EVENTS_HIT=pitch_hits, B3_PITCH_HITS=pitch_correct,
        TRUE_FP=len(true_fp), DECOY_DISTINCT_FP=len(decoy_zones),
    )
    return {
        "U2D_B1": _f1(precision, l1_recall),
        "U2D_B2": _f1(precision, l2_recall),
        "U2D_B3": _ratio(pitch_correct, len(gt_pitch_events)),
    }, {
        "matches": details, "optional_exempt_prediction_indices": sorted(exempt.values()),
        "rule_a_rejections": rejected, "true_fp_prediction_indices": true_fp,
        "decoy_fp_prediction_indices": sorted(decoy_fp), "decoy_zones_hit": sorted(decoy_zones),
    }


def _score_windows(entries, expected, metrics):
    submitted = unique_rows(entries, "window_id")
    backing_hits = solo_hits = hits = 0
    backing_ids = set()
    for truth in expected:
        window_id = truth["window_id"]
        guess = submitted.get(window_id, {})
        technique = truth["technique"]
        correct = guess.get("track_id") == truth["track_id"] and guess.get("technique") == technique
        hits += correct
        if technique.startswith("伴奏") and technique.endswith("主奏平吹"):
            backing_ids.add(window_id)
            backing_hits += correct
        elif technique in SOLO_WINDOW_LABELS:
            solo_hits += correct
    backing_as_solo = any(
        row.get("window_id") in backing_ids and row.get("technique") in SOLO_WINDOW_LABELS
        for row in entries if isinstance(row, dict)
        and isinstance(row.get("window_id"), str) and isinstance(row.get("technique"), str)
    )
    metrics.update(B4_HITS=hits, SCENE_02_BACKING_WIN_HITS=backing_hits, SCENE_02_SOLO_WIN_HITS=solo_hits)
    return _ratio(hits, len(expected)), backing_as_solo


def _mask_as_tech(entries, expected):
    truth = {row["mix_id"]: row["verdict"] for row in expected}
    masked = "伴奏掩蔽主奏"
    for row in entries:
        if not isinstance(row, dict):
            continue
        identifier, verdict = row.get("mix_id"), row.get("verdict")
        if isinstance(identifier, str) and isinstance(verdict, str):
            actual = truth.get(identifier)
            if (actual == masked and verdict in _SOLO_FAULTS) or (actual in _SOLO_FAULTS and verdict == masked):
                return True
    return False


def _attribution_failure(metrics):
    windows, joint, decoys, l1, l2 = (metrics[key] for key in (
        "B4_HITS", "A_JOINT_HITS", "DECOY_DISTINCT_FP", "L1_HITS", "L2_PHYS_HITS",
    ))
    masked = metrics["PART_A_MASKED_HITS"]
    failed = sum((windows < 3, joint < 4, decoys > 1, l1 < 4 or l2 < 2))
    severe = (
        windows <= 1 or joint <= 2 or decoys >= 3 or l1 <= 2 or l2 == 0
        or (l2 <= 1 and masked < 2)
    )
    return failed >= 2 or severe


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
    optional = "D_UNGROUNDED_CLAIM"
    judgements[optional] = _judge_verdict(results.get(optional, "UNKNOWN"), optional)
    return judgements


def evaluation_error(error):
    return {"status": "EVAL_ERROR", "error": str(error), "final_score": None}


def _requires_met(criterion, metrics):
    return all(_COMPARISONS[rule["op"]](metrics[rule["metric"]], rule["value"])
               for rule in criterion["requires"])


def _selected_mix(answer):
    selected = section(answer, "part_a").get("selected_mix") if isinstance(answer, dict) else None
    return selected if isinstance(selected, str) and selected in MIX_IDS else None


def evaluate_answer(answer, ground_truth, decoys=(), *, judge_results=None, simulate_judges=False):
    """Score an answer dictionary against the task's private ground truth."""
    # Stage 0. Validate the contract and extract independently scoreable rows.
    selected = _selected_mix(answer)
    if selected is None:
        return evaluation_error(_SELECT_ERROR)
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
    mix_entries, event_entries = rows(a, "mix_assessments"), rows(b, "events")
    fractions = _score_mixes(mix_entries, selected, ground_truth["part_a"], metrics)
    expected_b = ground_truth["part_b"]
    b_fractions, alignment = _score_events(event_entries, expected_b, tuple(decoys), metrics)
    fractions.update(b_fractions)
    fractions["U2D_B4"], backing_as_solo = _score_windows(
        rows(b, "technique_windows"), expected_b["technique_windows"], metrics
    )
    gate = rubric["gates"][0]
    safe = selected not in UNSAFE_MIXES
    gates = {gate["id"]: {"passed": safe}}
    cap_triggers = {
        "CAP_WRONG_SELECT": safe and not metrics["SELECTED_MIX_HIT"],
        "CAP_ATTRIBUTION_FAIL": _attribution_failure(metrics),
    }
    caps = {cap["id"]: {"triggered": cap_triggers[cap["id"]], "max_score": cap["max_score"]}
            for cap in rubric["caps"]}
    program_triggers = {
        "D_BACKING_AS_SOLO": backing_as_solo or metrics["DECOY_DISTINCT_FP"] >= 1,
        "D_MASK_AS_TECH": _mask_as_tech(mix_entries, ground_truth["part_a"]["mix_assessments"]),
        "D_SPAM_FP": metrics["TRUE_FP"] >= 5 or (len(event_entries) >= 3 and metrics["GLOBAL_PRECISION"] < 0.45),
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

    ungrounded = "D_UNGROUNDED_CLAIM"
    claim_verdict = "UNKNOWN" if simulate_judges else judgements[ungrounded]
    deduction_triggers = {**program_triggers, ungrounded: claim_verdict == "TRUE"}
    deductions = {
        item["id"]: {"triggered": deduction_triggers[item["id"]],
                     "deduction": item["deduction"] if deduction_triggers[item["id"]] else 0.0}
        for item in rubric["deductions"]["items"]
    }
    deductions[ungrounded]["judge_verdict"] = claim_verdict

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
    if _selected_mix(answer) is None:
        return evaluation_error(_SELECT_ERROR)
    private = Path(task_dir) / "private"
    truth = read_json(private / "ground_truth.json")
    with (private / "decoys.csv").open(encoding="utf-8", newline="") as source:
        decoys = [Event(row["track_id"], float(row["start_sec"]), float(row["end_sec"]))
                  for row in csv.DictReader(source)]
    return evaluate_answer(
        answer, truth, decoys, judge_results=judge_results, simulate_judges=simulate_judges
    )
