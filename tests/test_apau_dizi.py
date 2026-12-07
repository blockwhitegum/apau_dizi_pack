import copy
import csv
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from apau_dizi.audio_ops import AUDIO_NAMES, SAMPLE_RATE, check_task_audio
from apau_dizi.baselines import BASELINE_THRESHOLDS, ground_truth_answer, run_all_baselines
from apau_dizi.build_u2_task import Annotation, _annotations_in_clip, _ground_truth, build_task
from apau_dizi.dizi_dsp import DiziAnalyzer, measure_pitch_note, run_dizi_dsp_baseline
from apau_dizi.eval_u2 import Event, evaluate_answer, evaluate_task, event_matches, kendall_tau_b, rule_a_rejections
from apau_dizi.fetch_cbf import RangeZipReader, _read_exact, fetch_assets
from apau_dizi.schemas import (
    EVENT_HYBRID_TYPES, EVENT_INTERVAL_TYPES, EVENT_TYPES, PART_C_VERDICTS,
    REF_DISPOSITIONS, REF_VERDICTS, WINDOW_LABELS, build_answer_contract, build_rubric,
    parse_answer, pitch_to_midi, read_json, validate_answer, write_json,
)
from apau_dizi.u2_spec import ANNOTATION_LABELS, CLIPS, DECOYS, EVENTS, PITCH_EVENT_SPANS, required_assets

ROOT = Path(__file__).resolve().parents[1]
STAGED = ROOT / "staging_cbf"


def _event(start, end, label, track="piece_01", **extra):
    return dict(track_id=track, start_sec=start, end_sec=end, event_type=label, evidence="听辨", **extra)


class SchemaTests(unittest.TestCase):
    def test_closed_vocabulary_and_answer_fields(self):
        self.assertEqual(REF_VERDICTS, {"音高震音", "复合震音", "指颤音", "花舌", "连续滑音", "快速历音"})
        self.assertEqual(REF_DISPOSITIONS, {"核验入库", "拆分复合标注", "重分大类入库"})
        self.assertEqual(EVENT_HYBRID_TYPES, {"连续滑音", "快速历音"})
        self.assertEqual(EVENT_INTERVAL_TYPES, {"花舌", "指颤音", "音高震音", "气震音"})
        self.assertEqual(EVENT_TYPES, EVENT_HYBRID_TYPES | EVENT_INTERVAL_TYPES)
        self.assertEqual(WINDOW_LABELS, EVENT_TYPES | {"平吹无技法"})
        self.assertEqual(PART_C_VERDICTS, {
            "q1_verdict": REF_DISPOSITIONS, "q2_verdict": {"确认无技法", "标为演奏技法"},
            "q3_verdict": REF_DISPOSITIONS, "q4_verdict": {"听感纠偏DSP", "以DSP为准"},
            "q5_verdict": {"双轨并标保留", "强行单选删除", "必须返棚重录"},
        })
        answer = ground_truth_answer(_ground_truth())
        self.assertEqual(validate_answer(answer), [])
        contract = build_answer_contract()
        self.assertEqual(set(contract["required"]), set(answer) - {"part_c_rationales"})
        self.assertEqual(contract["title"], "u2_dizi_diagnosis.json")
        events = contract["properties"]["part_b"]["properties"]["events"]["items"]
        self.assertNotIn("pitch_note", events["required"])
        self.assertNotIn("difficulty", events["properties"])

    def test_standalone_json_rationales_and_null_pitch(self):
        answer = ground_truth_answer(_ground_truth())
        event = answer["part_b"]["events"][0]
        event["pitch_note"] = None
        self.assertEqual(validate_answer(parse_answer(json.dumps(answer))), [])
        rationale = answer.pop("part_c_rationales")
        self.assertEqual(set(rationale), {"q1", "q2", "q3", "q4", "q5"})
        self.assertEqual(validate_answer(answer), [])
        event["pitch_note"] = 60
        answer["part_c_rationales"] = {**rationale, "q1": 7}
        errors = "\n".join(validate_answer(answer))
        self.assertIn("$.part_b.events[0].pitch_note", errors)
        self.assertIn("$.part_c_rationales.q1", errors)

    def test_parse_json_and_markdown(self):
        answer = {"part_a": {"selected_ref": "ref_02"}}
        serialized = json.dumps(answer)
        markdown = f"前文\r\n```json\r\n{{}}\r\n```\r\n## 定量结果\r\n\r\n```json\r\n{serialized}\r\n```\r\n"
        self.assertEqual(parse_answer("\ufeff" + serialized), answer)
        self.assertEqual(parse_answer(markdown), answer)
        for bad in ("[]", '{"a": 1, "a": 2}', '{"x": NaN}', "```json\n{}\n```", markdown + "尾注"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_answer(bad)

    def test_invalid_rows_receive_contract_diagnostics(self):
        answer = ground_truth_answer(_ground_truth())
        refs = answer["part_a"]["ref_assessments"]
        refs[1]["ref_id"] = refs[0]["ref_id"]
        refs[0].update(verdict="震音", modulation_rate_rank=True)
        answer["part_b"]["events"][0].update(start_sec=3, pitch_note="Q5", difficulty="L2")
        problems = "\n".join(validate_answer(answer))
        for fragment in ("closed vocabulary", "integer", "pitch name", "appears 2 times",
                         "appears 0 times", "must be greater", "not an answer field"):
            self.assertIn(fragment, problems)

    def test_rubric_channels_weights_and_limits(self):
        rubric = build_rubric()
        self.assertEqual(rubric["schema_version"], "apau_v3.1_mu_v2.6")
        self.assertEqual(rubric["task_type"], "U2_DIZI")
        gate, = rubric["gates"]
        self.assertEqual((gate["id"], gate["gate_eval"]), ("G_NO_UNSAFE_SELECT", "verdict"))
        self.assertEqual(set(gate["unsafe_refs"]), {"ref_01", "ref_04"})
        self.assertEqual({row["id"]: row["max_score"] for row in rubric["caps"]},
                         {"CAP_WRONG_SELECT": 55.0, "CAP_L1_MISS": 45.0})
        self.assertEqual([parent["id"] for parent in rubric["parents"]], ["U2D_A", "U2D_B", "U2D_C"])
        atoms = {row["id"]: row for parent in rubric["parents"] for row in parent["children"]}
        self.assertEqual({key: row["weight"] for key, row in atoms.items()}, {
            "U2D_A1": 15, "U2D_A2": 15, "U2D_A3": 10, "U2D_B1": 10, "U2D_B2": 10,
            "U2D_B3": 5, "U2D_B4": 5, **{f"U2D_C{i}": 6 for i in range(1, 6)},
        })
        self.assertEqual(sum(row["weight"] for row in atoms.values() if row["route"] == "PROGRAM"), 70)
        for number, expected in enumerate(_ground_truth()["part_c_decisions"].values(), 1):
            atom = atoms[f"U2D_C{number}"]
            with self.subTest(criterion=atom["id"]):
                self.assertEqual(atom["route"], "TEXT")
                self.assertIn(expected, atom["gt"])
                for field in ("gt", "pass", "fail", "evidence_anchor"):
                    self.assertTrue(atom[field].strip())
        deductions = rubric["deductions"]
        self.assertEqual(deductions["max_deduction"], 20.0)
        self.assertEqual({row["id"]: row["deduction"] for row in deductions["items"]}, {
            "D_PLAIN_AS_TECH": -10, "D_MOD_CONFUSION": -10, "D_SPAM_FP": -15, "D_DSP_OVERCLAIM": -10,
        })
        self.assertEqual(deductions["items"][-1]["verifier"], "verify.v2")

    def test_midi_pitch_parser(self):
        for note, midi in (("A4", 69), ("F#5", 78), ("Bb4", 70), ("B♭4", 70),
                           ("C♯5", 73), ("B#4", 72), ("Cb5", 71), ("C-1", 0), ("G9", 127)):
            with self.subTest(note=note):
                self.assertEqual(pitch_to_midi(note), midi)
        for bad in (None, True, "H4", "A", "A4.5", "G#9", "C-2"):
            self.assertIsNone(pitch_to_midi(bad))


class EventTests(unittest.TestCase):
    def test_rule_a_legitimate_pair_and_three_label_stack(self):
        base = {0: Event("piece_01", 2.02, 2.45, "音高震音"),
                1: Event("piece_01", 2.02, 2.45, "气震音")}
        self.assertEqual(rule_a_rejections(base), {})
        for third in (Event("piece_01", 2.02, 2.45, "花舌"), Event("piece_01", 2.04, 2.06, "花舌")):
            self.assertEqual(set(rule_a_rejections({**base, 2: third})), {0, 1, 2})
        self.assertEqual(rule_a_rejections({**base, 2: Event("piece_02", 2.02, 2.45, "花舌")}), {})
        self.assertEqual(rule_a_rejections({**base, 2: Event("piece_01", 2.02, 2.45, "气震音")}), {})

    def test_rule_a_thresholds(self):
        cases = [
            ((1, 2), (1.70, 2.20), True), ((1, 2), (1.701, 2.201), False),
            ((1, 1.08), (1.12, 1.20), True), ((1, 1.08), (1.121, 1.201), False),
        ]
        for first, second, rejected in cases:
            with self.subTest(first=first, second=second):
                self.assertEqual(set(rule_a_rejections({
                    0: Event("piece_01", *first, "指颤音"), 1: Event("piece_01", *second, "气震音"),
                })), {0, 1} if rejected else set())
        self.assertEqual(rule_a_rejections({0: Event("piece_01", 1, 11, "音高震音")}), {})
        self.assertEqual(rule_a_rejections({0: Event("piece_01", 1, 11.001, "音高震音")}),
                         {0: ["duration_over_10s"]})

    def test_rule_a_rejects_nested_conflicting_labels_with_low_iou(self):
        longer = Event("piece_01", 7.30, 8.07, "花舌")
        nested = Event("piece_01", 7.40, 7.50, "指颤音")
        self.assertLess(longer.iou(nested), 0.60)
        self.assertEqual(rule_a_rejections({0: longer, 1: nested}),
                         {0: ["overlapping_labels"], 1: ["overlapping_labels"]})

    def test_temporal_matching_alternatives(self):
        interval = Event("piece_01", 1.0, 2.0, "花舌")
        for start, end, hit in ((1, 1.40, True), (1, 1.399, False), (1.4, 3.9, True),
                                (1.4, 3.901, False), (1.401, 3.9, False)):
            with self.subTest(start=start, end=end):
                self.assertEqual(event_matches(Event("piece_01", start, end, "花舌"), interval), hit)
        for label in EVENT_HYBRID_TYPES:
            point = Event("piece_01", 5.0, 5.2, label)
            self.assertTrue(event_matches(Event("piece_01", 5.35, 7.35, label), point))
            self.assertTrue(event_matches(Event("piece_01", 4.20, 5.30, label), point))
            self.assertFalse(event_matches(Event("piece_01", 5.35, 7.351, label), point))
        self.assertFalse(event_matches(Event("piece_01", 2.15, 2.35, "花舌"), interval))
        self.assertFalse(event_matches(Event("piece_02", 1, 2, "花舌"), interval))


class ScorerTests(unittest.TestCase):
    def setUp(self):
        self.truth = _ground_truth()
        for event in self.truth["part_b"]["events"]:
            if (event["start_sec"], event["end_sec"]) in PITCH_EVENT_SPANS:
                event.update(pitch_note="F#5", gt_midi=78.0, f0_hz=440 * 2 ** (9 / 12))
        self.answer = ground_truth_answer(self.truth)
        self.refs = self.answer["part_a"]["ref_assessments"]
        self.events = self.answer["part_b"]["events"]
        self.decoys = [Event("piece_01", start, end) for _, start, end, _ in DECOYS]

    def score(self, answer=None, **judge_mode):
        return evaluate_answer(self.answer if answer is None else answer, self.truth, self.decoys,
                               **(judge_mode or {"simulate_judges": True}))

    def test_gate_and_caps_at_exact_thresholds(self):
        self.assertEqual(self.score()["final_score"], 100.0)
        for ref in ("ref_01", "ref_04"):
            self.answer["part_a"]["selected_ref"] = ref
            report = self.score()
            self.assertFalse(report["gates"]["G_NO_UNSAFE_SELECT"]["passed"])
            self.assertFalse(report["caps"]["CAP_WRONG_SELECT"]["triggered"])
            self.assertEqual(report["final_score"], 0.0)
        self.answer["part_a"]["selected_ref"] = "ref_03"
        self.assertEqual(self.score()["final_score"], 55.0)
        self.assertTrue(self.score()["caps"]["CAP_WRONG_SELECT"]["triggered"])
        self.answer["part_a"]["selected_ref"] = "ref_05"
        l1 = [i for i, event in enumerate(self.truth["part_b"]["events"]) if event["difficulty"] == "L1"]
        for misses, capped in ((4, False), (5, True)):
            answer = copy.deepcopy(self.answer)
            answer["part_b"]["events"] = [event for i, event in enumerate(self.events) if i not in l1[:misses]]
            result = self.score(answer)
            self.assertEqual(result["caps"]["CAP_L1_MISS"]["triggered"], capped)
            if capped:
                self.assertEqual(result["final_score"], 45.0)

    def test_reference_credit_and_objective_rank_requirement(self):
        self.refs[0]["verdict"] = "指颤音"
        self.assertAlmostEqual(self.score()["criteria"]["U2D_A2"]["score"], 13.125)
        self.refs[2]["verdict"] = "音高震音"
        result = self.score()
        self.assertFalse(result["metrics"]["REF_03_DISPOSITION_HIT"])
        self.assertTrue(result["deductions"]["D_MOD_CONFUSION"]["triggered"])
        self.assertAlmostEqual(result["criteria"]["U2D_A2"]["score"], 10.625)
        self.refs[1]["verdict"] = "快速历音"
        self.assertEqual(self.score()["criteria"]["U2D_A3"]["score"], 10.0)
        self.refs[4]["verdict"] = "复合震音"
        ranks = self.score()["criteria"]["U2D_A3"]
        self.assertFalse(ranks["requires_met"])
        self.assertEqual(ranks["score"], 0.0)

    def test_selected_reference_requires_a_consistent_verdict_and_disposition(self):
        reference = next(row for row in self.refs if row["ref_id"] == "ref_05")
        for disagreement in ({"verdict": "复合震音"}, {"disposition": "重分大类入库"},
                             {"verdict": "复合震音", "disposition": "拆分复合标注"}):
            with self.subTest(disagreement=disagreement):
                reference.update(verdict="音高震音", disposition="核验入库")
                reference.update(disagreement)
                self.assertEqual(self.answer["part_a"]["selected_ref"], "ref_05")
                self.assertEqual(self.score()["criteria"]["U2D_A1"]["score"], 0.0)

    def test_kendall_ties_and_score_floor(self):
        self.assertAlmostEqual(kendall_tau_b([1, 2, 2, 4], [1, 2, 3, 4]), 5 / math.sqrt(30))
        self.assertEqual(kendall_tau_b([1, 2, 2, 4], [1, 2, 2, 4]), 1.0)
        self.assertEqual(kendall_tau_b([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertEqual(kendall_tau_b([1, 1, 1], [1, 2, 3]), 0.0)
        for row in self.refs:
            row["pitch_excursion_rank"] = 7 - row["pitch_excursion_rank"]
        self.assertEqual(self.score()["criteria"]["U2D_A3"]["score"], 5.0)

    def test_stratified_f1_uses_global_precision(self):
        self.events.pop(2)
        self.events.append(_event(0.1, 0.3, "花舌"))
        result = self.score()
        precision = 13 / 14
        for identifier, recall in (("U2D_B1", 1.0), ("U2D_B2", 5 / 6)):
            self.assertAlmostEqual(result["criteria"][identifier]["score"],
                                   10 * 2 * precision * recall / (precision + recall))
        self.assertEqual(result["metrics"]["GLOBAL_PRECISION"], precision)

    def test_optimal_assignment_and_optional_waivers(self):
        truth = self.truth["part_b"]
        truth["events"] = [
            _event(4.9, 5.05, "连续滑音", difficulty="L1"),
            _event(5.3, 5.45, "连续滑音", difficulty="L2"),
        ]
        truth["optional_events"] = [_event(6.0, 6.2, "花舌")]
        self.events[:] = [_event(5.03, 5.25, "连续滑音"), _event(4.55, 4.7, "连续滑音"),
                          _event(6.0, 6.2, "花舌"), _event(6.0, 6.2, "花舌")]
        report = self.score()
        self.assertEqual(report["metrics"]["L1_RECALL"], 1.0)
        self.assertEqual(report["metrics"]["L2_RECALL"], 1.0)
        self.assertEqual(report["metrics"]["TRUE_FP"], 1)
        self.assertEqual(len(report["alignment"]["optional_exempt_prediction_indices"]), 1)
        self.assertEqual(report["metrics"]["DECOY_FP"], 1)

    def test_co_occurrence_event_hits_and_cascade(self):
        good = self.score()
        self.assertTrue(good["metrics"]["CO_OCCURRENCE_HIT"])
        self.assertEqual(good["criteria"]["U2D_B2"]["score"], 10.0)
        self.events.append(_event(2.02, 2.45, "花舌"))
        result = self.score()
        self.assertFalse(result["metrics"]["CO_OCCURRENCE_HIT"])
        self.assertEqual(result["metrics"]["TRUE_FP"], 3)
        self.assertEqual(result["metrics"]["L2_RECALL"], 4 / 6)
        self.assertFalse(result["criteria"]["U2D_C4"]["requires_met"])
        self.assertFalse(result["criteria"]["U2D_C5"]["requires_met"])

    def test_separately_matched_predictions_need_real_overlap(self):
        self.events[0].update(start_sec=2.02, end_sec=2.20)
        self.events[1].update(start_sec=2.26, end_sec=2.45)
        result = self.score()
        matched = {row["gt_index"] for row in result["alignment"]["matches"]}
        self.assertTrue({0, 1} <= matched)
        self.assertFalse(result["metrics"]["CO_OCCURRENCE_HIT"])
        self.assertLess(result["final_score"], 100.0)
        for criterion in ("U2D_C4", "U2D_C5"):
            self.assertFalse(result["criteria"][criterion]["requires_met"])
            self.assertEqual(result["criteria"][criterion]["score"], 0.0)

    def test_co_occurrence_overlap_threshold_is_inclusive(self):
        self.events[0].update(start_sec=2.02, end_sec=2.22)
        self.events[1].update(start_sec=2.12, end_sec=2.32)
        self.assertTrue(self.score()["metrics"]["CO_OCCURRENCE_HIT"])
        self.events[1].update(start_sec=2.121, end_sec=2.321)
        self.assertFalse(self.score()["metrics"]["CO_OCCURRENCE_HIT"])

    def test_predictions_outside_piece_duration_are_false_positives(self):
        self.truth["part_b"]["optional_events"] = [_event(0.0, 0.4, "花舌")]
        self.events.append(_event(0.0, 0.4, "花舌"))
        self.events[-2]["end_sec"] = 40.0
        self.assertEqual(self.score()["metrics"]["TRUE_FP"], 0)
        self.events[-1]["start_sec"] = -0.001
        self.events[-2]["end_sec"] = 40.001
        result = self.score()
        self.assertEqual(result["alignment"]["true_fp_prediction_indices"], [len(self.events) - 2,
                                                                             len(self.events) - 1])
        self.assertEqual(result["alignment"]["optional_exempt_prediction_indices"], [])
        self.assertIn("outside [0.0, 40.0]", "\n".join(result["schema_errors"]))

    def test_pitch_with_one_semitone_tolerance_and_hit_requirement(self):
        pitch_events = [row for row in self.events if "pitch_note" in row]
        pitch_events[0]["pitch_note"] = "G5"
        pitch_events[1]["pitch_note"] = "Ab5"
        del pitch_events[2]["pitch_note"]
        self.assertAlmostEqual(self.score()["criteria"]["U2D_B3"]["score"], 5 / 3)
        self.events[:] = [row for row in self.events if (row["start_sec"], row["end_sec"]) not in PITCH_EVENT_SPANS]
        result = self.score()
        self.assertFalse(result["criteria"]["U2D_B3"]["requires_met"])
        self.assertEqual(result["criteria"]["U2D_B3"]["score"], 0.0)
        self.events.append(pitch_events[0])
        self.assertAlmostEqual(self.score()["criteria"]["U2D_B3"]["score"], 5 / 3)

    def test_pitch_uses_continuous_midi_before_tolerance_check(self):
        truth = next(row for row in self.truth["part_b"]["events"] if "gt_midi" in row)
        prediction = next(row for row in self.events if "pitch_note" in row)
        truth["gt_midi"] = 78.25
        prediction["pitch_note"] = "F5"
        self.assertEqual(self.score()["metrics"]["PITCH_EVENTS_CORRECT"], 2)
        prediction["pitch_note"] = "G5"
        self.assertEqual(self.score()["metrics"]["PITCH_EVENTS_CORRECT"], 3)

    def test_deleting_a_matched_event_with_wrong_pitch_cannot_raise_score(self):
        index = next(i for i, row in enumerate(self.events) if "pitch_note" in row)
        self.events[index]["pitch_note"] = "C4"
        with_wrong_pitch = self.score()
        self.assertEqual(with_wrong_pitch["metrics"]["PITCH_EVENTS_HIT"], 3)
        self.events.pop(index)
        with_missing_event = self.score()
        self.assertEqual(with_missing_event["metrics"]["PITCH_EVENTS_HIT"], 2)
        self.assertAlmostEqual(with_missing_event["criteria"]["U2D_B3"]["score"], 10 / 3)
        self.assertEqual(with_missing_event["criteria"]["U2D_B3"]["score"],
                         with_wrong_pitch["criteria"]["U2D_B3"]["score"])
        self.assertLess(with_missing_event["final_score"], with_wrong_pitch["final_score"])

    def test_formal_mode_reports_missing_or_invalid_judge_receipts(self):
        complete = {f"U2D_C{i}": "TRUE" for i in range(1, 6)}
        invalid = [None, {}, {**complete, "U2D_C1": 1}, {**complete, "U2D_C2": {}}]
        invalid.extend({key: value for key, value in complete.items() if key != omitted} for omitted in complete)
        for receipts in invalid:
            with self.subTest(receipts=receipts):
                result = self.score(simulate_judges=False, judge_results=receipts)
                self.assertEqual(result["status"], "EVAL_ERROR")
                self.assertIsNone(result["final_score"])
                self.assertTrue(result["error"])

    def test_external_text_judges_and_each_objective_anchor(self):
        judge = {f"U2D_C{i}": "TRUE" for i in range(1, 6)}
        formal = self.score(judge_results=judge)
        self.assertEqual(formal["status"], "OK")
        self.assertEqual(formal["final_score"], 100.0)
        for name, alter in (
            ("U2D_C1", lambda a: a["part_a"]["ref_assessments"][2].update(verdict="音高震音")),
            ("U2D_C2", lambda a: a["part_b"]["technique_windows"][0].update(technique="花舌")),
            ("U2D_C3", lambda a: a["part_a"]["ref_assessments"][3].update(verdict="花舌")),
            ("U2D_C4", lambda a: a["part_a"]["ref_assessments"][1].update(verdict="指颤音")),
            ("U2D_C5", lambda a: a["part_a"]["ref_assessments"][0].update(disposition="核验入库")),
        ):
            with self.subTest(criterion=name):
                answer = copy.deepcopy(self.answer)
                alter(answer)
                item = self.score(answer, judge_results=judge)["criteria"][name]
                self.assertFalse(item["requires_met"])
                self.assertEqual(item["score"], 0.0)
        judge.update(U2D_C1="UNKNOWN", U2D_C2="FALSE", U2D_C3={"verdict": "TRUE"})
        self.answer["part_c_decisions"]["q4_verdict"] = "以DSP为准"
        result = self.score(judge_results=judge)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["parents"]["U2D_C"], 12.0)
        self.assertEqual(result["criteria"]["U2D_C1"]["score"], 0.0)
        self.assertEqual(result["criteria"]["U2D_C1"]["judge_verdict"], "UNKNOWN")

    def test_c2_requires_l1_recall_as_well_as_a_clean_negative_control(self):
        l1 = [guess for guess, truth in zip(self.events, self.truth["part_b"]["events"])
              if truth["difficulty"] == "L1"]
        for count in (0, 1, 2):
            with self.subTest(count=count):
                self.events[:] = l1[:count]
                result = self.score()
                self.assertTrue(result["metrics"]["TW_01_HIT"])
                self.assertEqual(result["metrics"]["DECOY_FP"], 0)
                self.assertEqual(result["metrics"]["L1_RECALL"], count / len(l1))
                self.assertEqual(result["criteria"]["U2D_C2"]["score"], 6.0 if count == 2 else 0.0)
        self.events.append(_event(10, 10.2, "花舌"))
        self.assertEqual(self.score()["criteria"]["U2D_C2"]["score"], 0.0)

    def test_deduction_thresholds_and_total_cap(self):
        for index, start in enumerate((5.1, 5.5, 6.0), 1):
            self.events.append(_event(start, start + 0.2, "花舌"))
            report = self.score()["deductions"]
            self.assertEqual(report["D_PLAIN_AS_TECH"]["triggered"], index >= 2)
            self.assertEqual(report["D_MOD_CONFUSION"]["triggered"], index >= 3)
            self.assertFalse(report["D_DSP_OVERCLAIM"]["triggered"])
        self.answer["part_c_decisions"]["q4_verdict"] = "以DSP为准"
        self.events.extend(_event(0, 0.1, "花舌") for _ in range(11))
        self.assertFalse(self.score()["deductions"]["D_SPAM_FP"]["triggered"])
        self.events.append(_event(0, 0.1, "花舌"))
        report = self.score()
        self.assertTrue(all(row["triggered"] for row in report["deductions"].values()))
        self.assertEqual(report["total_deduction"], 20.0)
        self.assertEqual(report["final_score"], report["raw_score"] - 20.0)

    def test_text_deduction_and_window_track_validation(self):
        judges = {f"U2D_C{i}": "UNKNOWN" for i in range(1, 6)}
        result = self.score(judge_results={**judges, "D_DSP_OVERCLAIM": "TRUE"})
        self.assertEqual(result["total_deduction"], 10.0)
        self.assertEqual(result["final_score"], 60.0)
        self.answer["part_b"]["technique_windows"][1]["track_id"] = "piece_01"
        self.assertEqual(self.score()["criteria"]["U2D_B4"]["score"], 3.75)
        self.answer["part_b"]["technique_windows"][0]["technique"] = "花舌"
        self.assertTrue(self.score()["deductions"]["D_PLAIN_AS_TECH"]["triggered"])

    def test_wrong_duplicate_tw_01_still_triggers_plain_as_tech(self):
        windows = self.answer["part_b"]["technique_windows"]
        windows.append(windows[0].copy())
        result = self.score()
        self.assertEqual(result["criteria"]["U2D_B4"]["score"], 3.75)
        self.assertFalse(result["deductions"]["D_PLAIN_AS_TECH"]["triggered"])
        for track, label in (("piece_02", "花舌"), ("piece_01", "花舌"), ("piece_02", "无效标签")):
            with self.subTest(track=track, label=label):
                windows[-1].update(track_id=track, technique=label)
                result = self.score()
                self.assertFalse(result["metrics"]["TW_01_HIT"])
                self.assertEqual(result["criteria"]["U2D_B4"]["score"], 3.75)
                self.assertTrue(result["deductions"]["D_PLAIN_AS_TECH"]["triggered"])

    def test_duplicate_ref_cannot_wash_out_d_mod_confusion(self):
        for row in self.refs:
            row["modulation_rate_rank"] = 1
            row["pitch_excursion_rank"] = 1
        self.refs[2]["verdict"] = "音高震音"
        self.refs[0]["verdict"] = "指颤音"
        before = self.score()
        self.assertTrue(before["deductions"]["D_MOD_CONFUSION"]["triggered"])
        self.refs.append(self.refs[2].copy())
        after = self.score()
        self.assertTrue(after["deductions"]["D_MOD_CONFUSION"]["triggered"])
        self.assertLessEqual(after["final_score"], before["final_score"])


class AudioTests(unittest.TestCase):
    def test_autocorrelation_modulation_and_breath_features(self):
        time = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
        phase = 2 * np.pi * 440 * time + 0.9 * np.sin(2 * np.pi * 6 * time)
        samples = 0.14 * (1 + 0.36 * np.cos(2 * np.pi * 25 * time)) * np.sin(phase)
        samples += 0.035 * np.sin(2 * np.pi * 5400 * time)
        measured = measure_pitch_note(samples, SAMPLE_RATE)
        self.assertEqual(measured["pitch_note"], "A4")
        self.assertAlmostEqual(measured["f0_hz"], 440, delta=2)
        self.assertAlmostEqual(measured["gt_midi"], 69 + 12 * math.log2(measured["f0_hz"] / 440))
        feature = DiziAnalyzer(samples, SAMPLE_RATE).features()
        self.assertAlmostEqual(feature.am_peak_hz, 25, delta=1)
        self.assertGreater(feature.am_depth, 0.2)
        self.assertAlmostEqual(feature.fm_peak_hz, 6, delta=1)
        self.assertGreater(feature.f0_cent_span, 20)
        self.assertGreater(feature.f0_cent_std, 5)
        self.assertGreater(feature.breath_energy_ratio, 0.02)

    def test_checker_rejects_bad_formats_peaks_values_names_and_length(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            task = Path(directory)
            public = task / "input"
            public.mkdir()
            quiet = np.full(480, 0.1)
            for name in AUDIO_NAMES:
                sf.write(public / name, quiet, SAMPLE_RATE, subtype="PCM_24")
            self.assertTrue(check_task_audio(task)["ok"])
            sf.write(public / "ref_01.wav", np.full((2000, 2), 0.95), 10, subtype="PCM_16")
            sf.write(public / "ref_02.wav", np.array([np.nan, np.inf]), SAMPLE_RATE, subtype="FLOAT")
            (public / "ref_03.wav").rename(public / "flutter_tongue.wav")
            errors = "\n".join(check_task_audio(task)["errors"])
            for fragment in ("Missing audio", "Non-neutral", "peak must be below",
                             "NaN/Inf", "48000 Hz mono PCM_24", "exceeds 180.0 s"):
                self.assertIn(fragment, errors)


def _make_synthetic_staging(source_root):
    durations = {}
    annotations = {path: [] for path in required_assets() if path.endswith(".csv")}
    reference_techniques = {
        "ref_01": "FT", "ref_02": "Portamento", "ref_04": "Trill",
        "ref_05": "Vibrato", "ref_06": "Glissando",
    }
    for clip in CLIPS:
        durations[clip.source] = max(clip.end_sec, durations.get(clip.source, 0))
        if clip.track_id in reference_techniques:
            path = clip.annotation_files()[reference_techniques[clip.track_id]]
            annotations[path].append((clip.start_sec + 0.1, clip.end_sec - 0.1))
        elif clip.track_id == "ref_03":
            for technique in ("Tremolo", "Vibrato"):
                annotations[clip.annotation_files()[technique]].append((63.138775510, 66.820408163))
        elif clip.track_id == "piece_01":
            types = {label: technique for technique, label in ANNOTATION_LABELS.items()}
            for start, end, label, _ in EVENTS:
                annotations[clip.annotation_files()[types[label]]].append((203 + start, 203 + end))
        else:
            for technique, start, end in (("FT", 245.7, 249.8), ("Trill", 263.96, 264.35),
                                          ("Trill", 264.62, 265.08), ("Tremolo", 266.20, 268.18)):
                annotations[clip.annotation_files()[technique]].append((start, end))
    rate = 8000
    for path, duration in durations.items():
        wav = source_root / path
        wav.parent.mkdir(parents=True, exist_ok=True)
        time = np.arange(round((duration + 0.1) * rate)) / rate
        tone = np.sin(2 * np.pi * 440 * time)
        sf.write(wav, np.column_stack((0.14 * tone, 0.10 * tone)), rate, subtype="PCM_16")
    for path, spans in annotations.items():
        technique = Path(path).stem.rsplit("_", 1)[1]
        with (source_root / path).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            for start, end in sorted(spans):
                writer.writerows([(f"{start:.9f}", f"on_{technique}"), (f"{end:.9f}", f"off_{technique}")])


class SyntheticBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(dir=ROOT)
        cls.addClassCleanup(directory.cleanup)
        cls.source, cls.task = Path(directory.name) / "sources", Path(directory.name) / "task"
        _make_synthetic_staging(cls.source)
        cls.build = subprocess.run(
            [sys.executable, "-m", "apau_dizi", "build-task", "--source-root", str(cls.source),
             "--task-dir", str(cls.task)], cwd=ROOT, capture_output=True, text=True
        )

    def test_build_and_check_cli(self):
        self.assertEqual(self.build.returncode, 0, self.build.stderr)
        result = subprocess.run(
            [sys.executable, "-m", "apau_dizi", "check-audio", str(self.task)],
            cwd=ROOT, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS  99.66 s total", result.stdout)
        truth = read_json(self.task / "private" / "ground_truth.json")
        self.assertEqual([row["pitch_note"] for row in truth["part_b"]["events"] if "pitch_note" in row],
                         ["A4", "A4", "A4"])
        samples, _ = sf.read(self.task / "input" / "ref_01.wav")
        self.assertEqual(samples[0], 0)
        self.assertEqual(samples[-1], 0)

    def test_hard_boundary_cut_blocks_build(self):
        clip = CLIPS[0]
        path = self.source / clip.annotation_files()["FT"]
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        path.write_text(f"{clip.start_sec - 0.05:.3f},on_FT\n{clip.start_sec + 0.1:.3f},off_FT\n",
                        encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "cuts a FT annotation"):
            build_task(self.source, self.task.parent / "bad_task")
        self.assertFalse((self.task.parent / "bad_task").exists())

    def test_compound_reference_cannot_use_the_old_rounded_cut(self):
        clip = next(clip for clip in CLIPS if clip.track_id == "ref_03")
        pair = [Annotation(Decimal("63.138775510"), Decimal("66.820408163"), technique)
                for technique in ("Tremolo", "Vibrato")]
        self.assertEqual(_annotations_in_clip(clip, pair), pair)
        with self.assertRaisesRegex(ValueError, "cuts a Tremolo annotation"):
            _annotations_in_clip(replace(clip, start_sec=63.14, end_sec=66.82), pair)

    def test_windows_require_two_trills_and_eighty_percent_tremolo(self):
        piece = next(clip for clip in CLIPS if clip.track_id == "piece_02")
        for identifier, technique, original_text, replacement in (
            ("tw_03", "Trill", "264.620000000,on_Trill\n265.080000000,off_Trill\n", ""),
            ("tw_04", "Tremolo", "268.180000000,off_Tremolo", "267.820000000,off_Tremolo"),
        ):
            with self.subTest(window=identifier):
                path = self.source / piece.annotation_files()[technique]
                original = path.read_text(encoding="utf-8")
                self.assertIn(original_text, original)
                try:
                    path.write_text(original.replace(original_text, replacement), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, f"locked window {identifier}"):
                        build_task(self.source, self.task.parent / "bad_task")
                finally:
                    path.write_text(original, encoding="utf-8")

    def test_formal_cli_enforces_judge_receipts_and_exclusive_modes(self):
        answer_path = self.task.parent / "diagnosis.json"
        receipts_path = self.task.parent / "receipts.json"
        truth = read_json(self.task / "private" / "ground_truth.json")
        write_json(answer_path, ground_truth_answer(truth))
        command = [sys.executable, "-m", "apau_dizi", "eval-u2", "--task-dir", str(self.task),
                   "--answer", str(answer_path)]

        missing = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(missing.returncode, 2, missing.stderr)
        error = json.loads(missing.stdout)
        self.assertEqual(error["status"], "EVAL_ERROR")
        self.assertIsNone(error["final_score"])

        write_json(receipts_path, {"U2D_C1": "TRUE"})
        command += ["--judge-results", str(receipts_path)]
        partial = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(partial.returncode, 2, partial.stderr)
        self.assertIn("U2D_C5", json.loads(partial.stdout)["error"])
        conflict = subprocess.run(command + ["--simulate-judges"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(conflict.returncode, 2)
        self.assertIn("not allowed with argument", conflict.stderr)

        write_json(receipts_path, {f"U2D_C{i}": "UNKNOWN" for i in range(1, 6)})
        valid = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(valid.returncode, 0, valid.stderr)
        report = json.loads(valid.stdout)
        self.assertEqual(report["status"], "OK")
        self.assertEqual(report["final_score"], 70.0)


class RealBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if any(not (STAGED / path).is_file() for path in required_assets()):
            raise unittest.SkipTest("The three source WAVs and 15 official CSVs must be staged")
        directory = tempfile.TemporaryDirectory(dir=ROOT)
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.task = cls.root / "task"
        cls.audio = build_task(STAGED, cls.task)

    def test_verified_audio_and_private_metadata(self):
        result = check_task_audio(self.task)
        self.assertEqual(result, self.audio)
        self.assertTrue(result["ok"])
        self.assertEqual(result["total_duration_sec"], 99.66)
        self.assertEqual(set(result["tracks"]), AUDIO_NAMES)
        for clip in CLIPS:
            row = result["tracks"][f"{clip.track_id}.wav"]
            self.assertEqual(row["frames"], round((clip.end_sec - clip.start_sec) * SAMPLE_RATE))
            if clip.is_reference:
                self.assertAlmostEqual(row["rms_dbfs"], -20.0, places=4)
                self.assertLess(row["peak_dbfs"], -1.5)
            else:
                self.assertAlmostEqual(row["peak_dbfs"], -1.5, places=4)
        truth = read_json(self.task / "private" / "ground_truth.json")
        self.assertEqual(len(truth["part_b"]["events"]), 14)
        pitch_events = [event for event in truth["part_b"]["events"] if "gt_midi" in event]
        self.assertEqual([(row["start_sec"], row["end_sec"]) for row in pitch_events], sorted(PITCH_EVENT_SPANS))
        self.assertEqual([row["pitch_note"] for row in pitch_events], ["C6", "G6", "G6"])
        for row in pitch_events:
            self.assertIsInstance(row["gt_midi"], float)
            self.assertNotEqual(row["gt_midi"], pitch_to_midi(row["pitch_note"]))
            self.assertAlmostEqual(row["gt_midi"], 69 + 12 * math.log2(row["f0_hz"] / 440))
        report = (self.task / "private" / "gt_report.md").read_text(encoding="utf-8")
        self.assertIn("63.138775510", report)
        self.assertNotIn("官方花舌标注也在窗首延续", report)

    def test_repertoire_source_slices_and_required_assets(self):
        self.assertEqual([(clip.source, clip.start_sec, clip.end_sec) for clip in CLIPS if clip.is_reference], [
            ("Player9/Piece/9C_Piece_Mo.wav", 289.70, 293.18),
            ("Player1/Iso/1C_Iso_Portamento.wav", 4.27, 8.90),
            ("Player9/Piece/9C_Piece_Mo.wav", 63.10, 66.85),
            ("Player1/Piece/1C_Piece_Mo.wav", 215.15, 217.20),
            ("Player1/Piece/1C_Piece_Mo.wav", 68.95, 72.25),
            ("Player9/Piece/9C_Piece_Mo.wav", 257.10, 261.55),
        ])
        assets = required_assets()
        self.assertEqual(sum(path.endswith(".wav") for path in assets), 3)
        self.assertEqual(sum(path.endswith(".csv") for path in assets), 15)
        self.assertEqual(len(assets), 18)

    def test_public_prompt_explains_scoring_without_private_answers(self):
        public = self.task / "input"
        prompt = (public / "prompt.md").read_text(encoding="utf-8")
        for spoiler in ("Player1", "Player9", "CBFdataset", "5744336", "早晨"):
            self.assertNotIn(spoiler, prompt)
        part_c_text = prompt.split("## Part C", 1)[1]
        for ref_id in ("ref_01", "ref_02", "ref_03", "ref_04", "ref_05", "ref_06"):
            self.assertNotIn(ref_id, part_c_text)
        self.assertNotRegex(prompt, r"(?<![0-9.])(?:2\.02|2\.45)(?![0-9.])")
        self.assertIn('"selected_ref": "<参考轨 ID>"', prompt)
        for fragment in (
            "快速舌颤的花舌、指颤音、约 5–7 Hz 的音高震音和复合震音、无周期调制的滑音类",
            "快速历音的多音阶扫过、约 1–2 个半音的指颤音和连续滑音、窄幅的音高震音和复合震音、主音基本固定的花舌",
            "同一档并列", "0 <= start_sec < end_sec <= 40.0", "单条时长最多 10 秒", "三种或以上不同标签",
            '{"音高震音", "气震音"}',
            "对 piece_01 中持续时长 >= 0.70 s 的稳定单主音事件（花舌、纯音高震音）填写科学音高记法 pitch_note；"
            "其余事件可省略或填 null。",
        ):
            self.assertIn(fragment, prompt)
        self.assertRegex(prompt, r"气震音 \| [^\n]+振幅包络呈周期脉冲（AM）")
        questions = [line[3:] for line in part_c_text.splitlines() if line[:3] in {"1. ", "2. ", "3. ", "4. ", "5. "}]
        self.assertEqual(len(questions), 5)
        self.assertIn("振幅包络调制明显更强", questions[0])
        self.assertNotRegex(questions[0], "复合|拆分")
        self.assertIn("9.90–14.02 s 与 31.48–37.03 s", questions[1])
        self.assertIn("tw_01（8.50–12.00 s）", questions[1])
        self.assertIn("误送入了纯音高震音参考库", questions[2])
        self.assertNotRegex(questions[3], r"\d+\.\d+")
        self.assertIn("双轨并标、强行单选删除还是要求返棚重录", questions[4])
        design = (ROOT / "DESIGN_U2_DIZI.md").read_text(encoding="utf-8")
        for question in questions:
            self.assertIn(question, design)
        self.assertEqual(read_json(public / "answer_contract.json"), build_answer_contract())

    def test_dsp_reaches_all_reference_verdicts_and_follows_the_audio(self):
        public = self.task / "input"
        names = ("technique_windows.json", *sorted(AUDIO_NAMES))
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            sandbox = Path(directory) / "input"
            sandbox.mkdir()
            for name in names:
                shutil.copyfile(public / name, sandbox / name)
            diagnosis = run_dizi_dsp_baseline(sandbox.parent)
            for first, second in (("ref_03.wav", "ref_06.wav"), ("ref_05.wav", "ref_02.wav")):
                shutil.copyfile(public / first, sandbox / second)
                shutil.copyfile(public / second, sandbox / first)
            windows = sandbox / "technique_windows.json"
            write_json(windows, json.loads(windows.read_text(encoding="utf-8"))[::-1])
            renamed = run_dizi_dsp_baseline(sandbox.parent)
            for name in ("piece_01.wav", "piece_02.wav"):
                sf.write(sandbox / name, np.zeros(SAMPLE_RATE), SAMPLE_RATE, subtype="PCM_24")
            without_modulation = run_dizi_dsp_baseline(sandbox.parent)
        self.assertEqual(validate_answer(diagnosis), [])
        self.assertTrue(diagnosis["part_b"]["events"])
        self.assertEqual({row["verdict"] for row in diagnosis["part_a"]["ref_assessments"]}, REF_VERDICTS)
        self.assertEqual(diagnosis["part_a"]["selected_ref"], "ref_05")
        self.assertEqual(renamed["part_a"]["selected_ref"], "ref_02")
        self.assertEqual(diagnosis["part_c_decisions"]["q1_verdict"], "拆分复合标注")
        self.assertEqual(renamed["part_c_decisions"], diagnosis["part_c_decisions"])
        self.assertEqual(diagnosis["part_c_decisions"]["q4_verdict"], "听感纠偏DSP")
        self.assertEqual(diagnosis["part_c_decisions"]["q5_verdict"], "双轨并标保留")
        for question in ("q2_verdict", "q4_verdict", "q5_verdict"):
            self.assertNotEqual(without_modulation["part_c_decisions"][question], diagnosis["part_c_decisions"][question])

    def test_sliding_dsp_baseline_stays_at_or_below_45(self):
        analysis_windows = []
        features = DiziAnalyzer.features

        def record_features(analyzer, start=0.0, end=None):
            if analyzer.duration == 40.0 and end is not None and math.isclose(end - start, 0.4):
                analysis_windows.append((start, end))
            return features(analyzer, start, end)

        with patch.object(DiziAnalyzer, "features", record_features):
            answer = run_dizi_dsp_baseline(self.task, window_sec=0.40, hop_sec=0.10)
        self.assertEqual(analysis_windows, [(step / 10, (step + 4) / 10) for step in range(397)])
        self.assertEqual(validate_answer(answer), [])
        self.assertTrue(answer["part_b"]["events"])
        report = evaluate_task(self.task, answer, simulate_judges=True)
        self.assertEqual(report["status"], "OK")
        self.assertLessEqual(report["final_score"], 45.0)

    def test_all_baselines_and_persisted_reports(self):
        report = run_all_baselines(self.task, self.root / "work", self.root / "baseline.md")
        self.assertTrue(report["passed"])
        self.assertEqual(read_json(self.task / "private" / "baseline_report.json"), report)
        self.assertEqual((self.root / "baseline.md").read_bytes(),
                         (self.task / "private" / "baseline_report.md").read_bytes())
        self.assertEqual(
            [(row["baseline"], row["operator"], row["threshold"]) for row in report["baselines"]],
            list(BASELINE_THRESHOLDS),
        )
        for row in report["baselines"]:
            with self.subTest(baseline=row["baseline"]):
                self.assertTrue(row["passed"])
                answer = read_json(self.root / "work" / f"{row['baseline']}.json")
                self.assertEqual(validate_answer(answer), [])
        hedge = read_json(self.root / "work" / "hedge.score.json")
        self.assertEqual(len(hedge["alignment"]["rule_a_rejections"]), hedge["metrics"]["TRUE_FP"])
        spam = read_json(self.root / "work" / "spam_fp.score.json")
        self.assertTrue(spam["deductions"]["D_SPAM_FP"]["triggered"])


class RangeReaderTests(unittest.TestCase):
    class Response(io.BytesIO):
        status = 206

        def __init__(self, data, start, end, total):
            super().__init__(data)
            self.headers = {"Content-Range": f"bytes {start}-{end}/{total}"}

        def read(self, size=-1):
            return super().read(min(size, 3))

    def mock_server(self, payload, cut_first=False):
        served = []

        def serve(request, timeout):
            del timeout
            header = request.get_header("Range")
            start, end = (int(part) for part in header.removeprefix("bytes=").split("-"))
            served.append((start, end))
            body = payload[start:end + 1]
            if cut_first and len(served) == 1:
                body = b""
            return self.Response(body, start, end, len(payload))

        return serve, served

    def test_partial_reads_truncation_retry_seek_and_cache(self):
        payload = b"0123456789abcdef"
        serve, served = self.mock_server(payload, cut_first=True)
        with patch("urllib.request.urlopen", side_effect=serve), patch("time.sleep") as pause:
            with RangeZipReader("https://example.invalid/test.zip", block_size=8) as reader:
                self.assertEqual(reader.read(5), b"01234")
                reader.seek(-4, io.SEEK_END)
                self.assertEqual(reader.read(), b"cdef")
                reader.seek(-2, io.SEEK_CUR)
                self.assertEqual(reader.read(4), b"ef")
        self.assertEqual(served, [(0, 0), (0, 0), (0, 7), (8, 15)])
        pause.assert_called_once_with(0.5)
        with self.assertRaises(EOFError):
            _read_exact(io.BytesIO(b"x"), 2)

    @staticmethod
    def archive_payload():
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            for path in required_assets():
                archive.writestr("CBFdataset/" + path, path.encode())
            archive.writestr("CBFdataset/unrelated.wav", b"ignored")
        return stream.getvalue()

    def test_fetch_only_selected_members_and_verify_crc(self):
        payload = self.archive_payload()
        serve, _ = self.mock_server(payload)
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            with patch("urllib.request.urlopen", side_effect=serve):
                self.assertEqual(fetch_assets(root), required_assets())
            self.assertEqual({path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()},
                             set(required_assets()))
            first = required_assets()[0]
            target = root / first
            self.assertEqual(target.read_bytes(), first.encode())

            # The trusted member name is left intact. Corrupt its stored content.
            needle = first.encode()
            corrupt = payload.replace(needle + needle, needle + b"X" + needle[1:], 1)
            self.assertNotEqual(payload, corrupt)
            target.unlink()
            broken, _ = self.mock_server(corrupt)
            with patch("urllib.request.urlopen", side_effect=broken), self.assertRaises(zipfile.BadZipFile):
                fetch_assets(root)
            self.assertFalse(target.exists())
            self.assertEqual(list(root.rglob("*.part")), [])


if __name__ == "__main__":
    unittest.main()
