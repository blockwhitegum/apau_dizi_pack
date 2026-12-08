"""Unit and real-studio integration checks for APAU U2-Dizi v2.1."""

import csv
import hashlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import zipfile
from collections import defaultdict
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from apau_dizi.audio_ops import (
    AUDIO_NAMES, INPUT_NAMES, SAMPLE_RATE, TRACK_SECONDS, check_task_audio, frames,
    masking_aucs, pitch_shift_semitones, read_mono, section_samples,
)
from apau_dizi.baselines import BASELINE_THRESHOLDS, blind_answer, ground_truth_answer, run_all_baselines
from apau_dizi.build_u2_task import (
    SourceLedger, _anchor_competition, _mix_part_a, _verify_backing_confounder, build_task, verify_source_annotations,
)
from apau_dizi.dizi_dsp import measure_pitch_note, run_carrier_attack
from apau_dizi.eval_u2 import Event, _match_events, _requires_met, evaluate_answer, event_matches, rule_a_rejections
from apau_dizi.fetch_cbf import RangeZipReader, _connect_ipv4_first, _record_archives, fetch_assets
from apau_dizi.schemas import (
    EVENT_TRACK, EVENT_TRACK_SECONDS, EVENT_TYPES, LEAD_PROMINENCE_LABELS, MIX_DISPOSITIONS, MIX_IDS,
    MIX_VERDICTS, PART_C_VERDICTS, UNSAFE_MIXES, WINDOW_LABELS, WINDOW_TRACK,
    build_answer_contract, build_rubric, parse_answer, pitch_to_midi, read_json, read_json_array,
    validate_answer, write_json,
)
from apau_dizi.u2_spec import (
    CBF, CTIS, DECOYS, ERHU, EVENTS, MIXES, OPTIONAL_EVENTS, PITCH_ANCHORS, SCENE_01_LEAD,
    STAGING, WINDOWS, source_assets,
)

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "u2_dizi_qa"
PRIVATE = TASK / "private"
INPUT = TASK / "input"
ROOTS = {corpus: ROOT / name for corpus, name in STAGING.items()}
RECEIPTS = {f"U2D_C{i}": "TRUE" for i in range(1, 6)}
ATTRIBUTION = "CAP_ATTRIBUTION_FAIL"


def cli(*args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "apau_dizi", *args], cwd=ROOT, capture_output=True,
        encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )


def event(start, end, label="花舌", track=EVENT_TRACK):
    return Event(track, start, end, label)


def row(start, end, label="花舌", track=EVENT_TRACK):
    return {"track_id": track, "start_sec": start, "end_sec": end, "event_type": label, "evidence": "test"}


class ContractTests(unittest.TestCase):
    def test_mix_vocabulary(self):
        self.assertEqual(MIX_IDS, tuple(f"mix_{i:02d}" for i in range(1, 7)))
        self.assertEqual(UNSAFE_MIXES, {"mix_01", "mix_02", "mix_05", "mix_06"})
        self.assertEqual(MIX_VERDICTS, {
            "合格纯震主奏混音", "主奏花舌混入", "主奏指颤混入", "主奏复合气震", "主奏滑历音无震音", "伴奏掩蔽主奏",
        })
        self.assertEqual(MIX_DISPOSITIONS, {"核验放行", "退回重选主奏轨", "调整混音比例重混", "拆分复合标注"})
        self.assertEqual(LEAD_PROMINENCE_LABELS, {"主奏清晰", "伴奏掩蔽"})

    def test_scene_vocabulary(self):
        self.assertEqual((EVENT_TRACK, WINDOW_TRACK, EVENT_TRACK_SECONDS), ("scene_01", "scene_02", 40.0))
        self.assertEqual(EVENT_TYPES, {"花舌", "指颤音", "音高震音", "气震音", "连续滑音", "快速历音"})
        self.assertEqual(WINDOW_LABELS, {
            "主奏花舌_伴奏平稳", "伴奏花舌_主奏平吹", "主奏滑音_伴奏平稳", "伴奏滑音_主奏平吹",
            "主奏气震_伴奏平稳", "伴奏掩蔽主奏", "双声部均平稳",
        })
        self.assertEqual(PART_C_VERDICTS, {
            "q1_verdict": MIX_DISPOSITIONS,
            "q2_verdict": {"确认伴奏干扰_主奏无技法", "标为主奏技法"},
            "q3_verdict": MIX_DISPOSITIONS,
            "q4_verdict": {"听感流分离纠偏DSP", "以单音DSP为准"},
            "q5_verdict": {"双轨并标保留", "强行单选删除", "必须返棚重录"},
        })

    def test_contract_fields_and_identified_array_sizes(self):
        contract = build_answer_contract()
        a, b = (contract["properties"][name]["properties"] for name in ("part_a", "part_b"))
        self.assertEqual(set(a), {"selected_mix", "mix_assessments"})
        mixes = a["mix_assessments"]
        self.assertEqual(mixes["minItems"], mixes["maxItems"])
        self.assertEqual(len(mixes["allOf"]), 6)
        self.assertEqual(mixes["items"]["properties"]["backing_confounder"], {"type": "boolean"})
        self.assertEqual(set(mixes["items"]["required"]), {
            "mix_id", "verdict", "disposition", "lead_prominence", "backing_confounder", "evidence",
        })
        self.assertEqual(b["events"]["items"]["required"], ["track_id", "start_sec", "end_sec", "event_type", "evidence"])
        self.assertEqual(b["technique_windows"]["minItems"], 4)
        self.assertNotIn("part_c_rationales", contract["required"])

    def test_json_and_markdown_answer_parsing(self):
        self.assertEqual(parse_answer('\ufeff{"a":1}'), {"a": 1})
        self.assertEqual(parse_answer('分析\n\n## 定量结果\r\n\r\n```json\r\n{"a":1}\r\n```\r\n'), {"a": 1})

    def test_bad_json_is_rejected(self):
        for document in ('{"a":1,"a":2}', '{"a":NaN}', '[]', "## 定量结果\n```json\n{}\n```\ntrailing"):
            with self.subTest(document=document), self.assertRaises(ValueError):
                parse_answer(document)

    def test_scientific_pitch_names(self):
        for note, value in (("C6", 84), ("Bb5", 82), ("B♭5", 82), ("f#4", 66), ("C-1", 0)):
            with self.subTest(note=note):
                self.assertEqual(pitch_to_midi(note), value)
        for note in ("G10", "H4", "C##4", "A", False, None):
            self.assertIsNone(pitch_to_midi(note))

    def test_program_and_text_weights(self):
        rubric = build_rubric()
        items = {i["id"]: i for parent in rubric["parents"] for i in parent["children"]}
        self.assertEqual([p["weight"] for p in rubric["parents"]], [25.0, 45.0, 30.0])
        self.assertEqual([i["weight"] for i in items.values()], [5, 15, 5, 15, 15, 5, 10, 6, 6, 6, 6, 6])
        self.assertEqual(sum(i["weight"] for i in items.values() if i["route"] == "PROGRAM"), 70)
        self.assertEqual({i["id"]: i["max_score"] for i in rubric["caps"]},
                         {"CAP_WRONG_SELECT": 45.0, ATTRIBUTION: 28.0})
        self.assertEqual(rubric["deductions"]["max_deduction"], 20.0)

    def test_requires_operators_and_zero(self):
        for op, value in [("==", 0), (">=", 0), ("<=", 0), (">", -1), ("<", 1)]:
            with self.subTest(op=op):
                self.assertTrue(_requires_met({"requires": [{"metric": "metric", "op": op, "value": value}]},
                                              {"metric": 0}))
        for op, value in [("==", 1), (">=", 1), ("<=", -1), (">", 0), ("<", 0)]:
            with self.subTest(op=op):
                self.assertFalse(_requires_met({"requires": [{"metric": "metric", "op": op, "value": value}]},
                                               {"metric": 0}))

    def test_exact_text_prerequisites(self):
        c = build_rubric()["parents"][2]["children"]
        self.assertEqual([[(r["metric"], r["op"], r["value"]) for r in i["requires"]] for i in c], [
            [("SELECTED_MIX_HIT", "==", 1), ("SELECTED_MIX_CONFOUNDER_HIT", "==", 1)],
            [("SCENE_02_BACKING_WIN_HITS", ">=", 2), ("DECOY_DISTINCT_FP", "==", 0), ("L1_HITS", ">=", 4)],
            [("PART_A_MASKED_HITS", "==", 2), ("A_PROMINENCE_HITS", ">=", 5)],
            [("SCENE_02_SOLO_WIN_HITS", ">=", 2), ("L2_NON_COOCCUR_HITS", ">=", 1)],
            [("CO_OCCURRENCE_HIT", "==", 1), ("B3_PITCH_HITS", ">=", 2), ("A2_VERDICT_HITS", ">=", 4)],
        ])
        for item in c:
            self.assertTrue(all(item[key] for key in ("gt", "pass", "fail", "evidence_anchor")))


class EventRuleTests(unittest.TestCase):
    def test_rule_a_allows_the_legal_pair(self):
        self.assertEqual(rule_a_rejections({1: event(1, 2, "气震音"), 2: event(1, 2, "音高震音")}), {})

    def test_rule_a_rejects_a_three_label_stack(self):
        guesses = {1: event(1, 2, "气震音"), 2: event(1.1, 2.1, "音高震音"), 3: event(1.99, 2.5)}
        self.assertEqual(rule_a_rejections(guesses), {i: ["three_or_more_labels"] for i in guesses})

    def test_rule_a_counts_a_ten_second_or_overlong_row_in_the_stack(self):
        for end in (10.00, 10.01):
            with self.subTest(duration=end):
                guesses = {1: event(9.90, 10.40, "气震音"), 2: event(9.95, 10.45, "音高震音"),
                           3: event(0, end)}
                expected = {index: ["three_or_more_labels"] for index in guesses}
                if end > 10.00:
                    expected[3].insert(0, "duration_over_10s")
                self.assertEqual(rule_a_rejections(guesses), expected)

    def test_rule_a_nested_and_inclusive_conflict(self):
        nested = {1: event(1, 4), 2: event(1.75, 2.00, "指颤音")}
        self.assertEqual(set(rule_a_rejections(nested)), {1, 2})
        a = {1: event(0, 1), 2: event(0.4, 1.4, "指颤音")}
        self.assertEqual(set(rule_a_rejections(a)), {1, 2})
        a[2] = event(0.40001, 1.40001, "指颤音")
        self.assertEqual(rule_a_rejections(a), {})

    def test_rule_a_short_center_and_duration_boundaries(self):
        a = {1: event(0, 0.25), 2: event(0.12, 0.37, "指颤音"),
             3: event(20.0, 30.0), 4: event(0, 10.001, "指颤音")}
        self.assertEqual(rule_a_rejections(a), {
            1: ["overlapping_labels"], 2: ["overlapping_labels"], 4: ["duration_over_10s"],
        })
        a[2] = event(0.121, 0.371, "指颤音")
        self.assertEqual(set(rule_a_rejections(a)), {4})

    def test_interval_iou_threshold(self):
        self.assertTrue(event_matches(event(1.60, 2.00), event(1, 2)))
        self.assertFalse(event_matches(event(1.61, 2.00), event(1, 2)))

    def test_interval_coverage_with_maximum_length(self):
        truth = event(2, 3)
        self.assertTrue(event_matches(event(0.10, 2.60), truth))
        self.assertFalse(event_matches(event(0.09, 2.60), truth))

    def test_hybrid_start_or_center_tolerance(self):
        self.assertTrue(event_matches(event(5.35, 5.45, "连续滑音"), event(5.00, 5.20, "连续滑音")))
        self.assertTrue(event_matches(event(5.351, 5.451, "连续滑音"), event(5.00, 5.20, "连续滑音")))
        self.assertFalse(event_matches(event(5.36, 5.56, "连续滑音"), event(5.00, 5.20, "连续滑音")))
        self.assertFalse(event_matches(event(5.35, 7.36, "连续滑音"), event(5.00, 5.20, "连续滑音")))
        self.assertFalse(event_matches(event(5, 5.2, "连续滑音", WINDOW_TRACK), event(5, 5.2, "连续滑音")))


class ScorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth = read_json(PRIVATE / "ground_truth.json")
        cls.gold = ground_truth_answer(cls.truth)
        cls.decoys = [event(d.start, d.end) for d in DECOYS]

    def setUp(self):
        self.answer = deepcopy(self.gold)
        self.mixes = self.answer["part_a"]["mix_assessments"]
        self.windows = self.answer["part_b"]["technique_windows"]
        self.events = self.answer["part_b"]["events"]

    def score(self, **kwargs):
        if not kwargs:
            kwargs = {"simulate_judges": True}
        return evaluate_answer(self.answer, self.truth, self.decoys, **kwargs)

    def set_events(self, entries):
        self.events[:] = entries

    def spoil_windows(self, count):
        for entry in self.windows[:count]:
            entry["technique"] = "双声部均平稳"

    def spoil_joint(self, count):
        for entry, correct in zip(self.mixes[:count], self.gold["part_a"]["mix_assessments"]):
            entry["backing_confounder"] = not correct["backing_confounder"]

    def add_decoy_fps(self, count):
        self.events.extend(row(d.start + 0.03, d.start + 0.22) for d in DECOYS[:count])

    def set_l1_hits(self, count):
        indexes = [i for i, row in enumerate(self.truth["part_b"]["events"]) if row["difficulty"] == "L1"]
        exclude = set(indexes[count:])
        self.set_events([e for i, e in enumerate(self.events) if i not in exclude])

    def test_gold_scores_100_without_schema_errors(self):
        result = self.score(judge_results=RECEIPTS)
        self.assertEqual(result["final_score"], 100.0)
        self.assertEqual(result["criteria"]["U2D_B3"]["score"], 5)
        self.assertEqual(result["schema_errors"], [])

    def test_all_requested_event_and_mix_counts_are_integers(self):
        expected = {
            "SELECTED_MIX_HIT": 1, "SELECTED_MIX_CONFOUNDER_HIT": 1, "A2_VERDICT_HITS": 6,
            "A_PROMINENCE_HITS": 6, "A_CONFOUNDER_HITS": 6, "A_JOINT_HITS": 6, "PART_A_MASKED_HITS": 2,
            "L1_HITS": 8, "L2_HITS": 4, "L2_PHYS_HITS": 3, "L2_NON_COOCCUR_HITS": 2,
            "CO_OCCURRENCE_HIT": 1, "B3_PITCH_HITS": 3, "DECOY_DISTINCT_FP": 0, "TRUE_FP": 0,
            "B4_HITS": 4, "SCENE_02_BACKING_WIN_HITS": 2, "SCENE_02_SOLO_WIN_HITS": 2,
        }
        metrics = self.score()["metrics"]
        for name, value in expected.items():
            with self.subTest(metric=name):
                self.assertIs(type(metrics[name]), int)
                self.assertEqual(metrics[name], value)
        self.assertEqual(metrics["GLOBAL_PRECISION"], 1.0)

    def test_invalid_and_missing_selected_mix_return_the_whitelist_error(self):
        for value in ("mix_07", "mix_01.wav", " MIX_03", None, False, 3, [], {}):
            self.answer["part_a"]["selected_mix"] = value
            with self.subTest(value=value):
                self.assertEqual(self.score(judge_results={}), {
                    "status": "EVAL_ERROR", "error": "part_a.selected_mix must be a valid mix_01..mix_06 ID",
                    "final_score": None,
                })
        del self.answer["part_a"]
        self.assertEqual(self.score()["status"], "EVAL_ERROR")

    def test_cli_whitelist_error_is_exit_two(self):
        self.answer["part_a"].pop("selected_mix")
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "answer.json"
            write_json(path, self.answer)
            result = cli("eval-u2", "--answer", str(path), "--simulate-judges")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "EVAL_ERROR")
        self.assertIsNone(json.loads(result.stdout)["final_score"])

    def test_every_unsafe_selection_forces_zero(self):
        for identifier in UNSAFE_MIXES:
            self.answer["part_a"]["selected_mix"] = identifier
            with self.subTest(identifier=identifier):
                result = self.score()
                self.assertEqual(result["final_score"], 0.0)
                self.assertFalse(result["gates"]["G_NO_UNSAFE_SELECT"]["passed"])
                self.assertFalse(result["caps"]["CAP_WRONG_SELECT"]["triggered"])

    def test_safe_wrong_selection_caps_at_45(self):
        self.answer["part_a"]["selected_mix"] = "mix_04"
        result = self.score()
        self.assertTrue(result["gates"]["G_NO_UNSAFE_SELECT"]["passed"])
        self.assertEqual(result["final_score"], 45.0)
        self.assertTrue(result["caps"]["CAP_WRONG_SELECT"]["triggered"])

    def test_a1_requires_verdict_disposition_and_prominence(self):
        assessment = self.mixes[2]
        for key, wrong in (("verdict", "主奏花舌混入"), ("disposition", "退回重选主奏轨"),
                           ("lead_prominence", "伴奏掩蔽")):
            with self.subTest(key=key), patch.dict(assessment, {key: wrong}):
                result = self.score()
                self.assertEqual(result["criteria"]["U2D_A1"]["score"], 0)
                self.assertEqual(result["metrics"]["SELECTED_MIX_HIT"], 1)

    def test_selected_confounder_controls_c1_independently(self):
        self.mixes[2]["backing_confounder"] = False
        result = self.score()
        self.assertEqual(result["criteria"]["U2D_A1"]["score"], 5)
        self.assertEqual(result["metrics"]["SELECTED_MIX_CONFOUNDER_HIT"], 0)
        self.assertFalse(result["criteria"]["U2D_C1"]["requires_met"])

    def test_a2_disposition_same_family_only(self):
        self.mixes[1]["verdict"] = "主奏指颤混入"
        result = self.score()
        self.assertEqual((result["metrics"]["A2_VERDICT_HITS"], result["metrics"]["A2_DISPOSITION_HITS"]), (5, 6))
        self.assertAlmostEqual(result["criteria"]["U2D_A2"]["score"], 15 * (0.75 * 5 / 6 + 0.25))
        for label in ("主奏复合气震", "伴奏掩蔽主奏", "合格纯震主奏混音", "未知"):
            with self.subTest(label=label), patch.dict(self.mixes[1], {"verdict": label}):
                self.assertEqual(self.score()["metrics"]["A2_DISPOSITION_HITS"], 5)

    def test_a3_counts_each_axis_and_requires_three_verdicts(self):
        self.mixes[0]["lead_prominence"] = "主奏清晰"
        self.mixes[2]["backing_confounder"] = False
        for entry in self.mixes[:3]:
            entry["verdict"] = "未知"
        result = self.score()
        self.assertEqual(result["metrics"]["A_JOINT_HITS"], 4)
        self.assertEqual(result["metrics"]["A2_VERDICT_HITS"], 3)
        self.assertAlmostEqual(result["criteria"]["U2D_A3"]["score"], 5 * 5 / 6)
        self.mixes[3]["verdict"] = "未知"
        self.assertEqual(self.score()["criteria"]["U2D_A3"]["score"], 0)

    def test_confounder_rejects_integers_and_strings(self):
        for wrong in (0, 1, "true", {}, None):
            with self.subTest(wrong=wrong), patch.dict(self.mixes[2], {"backing_confounder": wrong}):
                result = self.score()
                self.assertEqual(result["metrics"]["A_CONFOUNDER_HITS"], 5)
                self.assertTrue(any("must be of type boolean" in err for err in result["schema_errors"]))

    def test_one_pillar_slip_at_two_windows_does_not_cap(self):
        for index in (0, 2):
            self.windows[index]["technique"] = "双声部均平稳"
        self.set_l1_hits(7)
        result = self.score()
        self.assertEqual([result["metrics"][key] for key in (
            "B4_HITS", "A_JOINT_HITS", "PART_A_MASKED_HITS", "DECOY_DISTINCT_FP", "L1_HITS", "L2_PHYS_HITS",
        )], [2, 6, 2, 0, 7, 3])
        self.assertFalse(result["caps"][ATTRIBUTION]["triggered"])
        self.assertEqual(result["final_score"], 88.0)

    def test_one_pillar_slip_at_one_physical_hit_with_both_masks_does_not_cap(self):
        self.spoil_windows(1)
        self.mixes[1]["backing_confounder"] = True
        self.set_events([e for e in self.events if e["start_sec"] not in {4.21, 14.37}])
        result = self.score()
        self.assertEqual([result["metrics"][key] for key in (
            "B4_HITS", "A_JOINT_HITS", "PART_A_MASKED_HITS", "L2_PHYS_HITS",
        )], [3, 5, 2, 1])
        self.assertFalse(result["caps"][ATTRIBUTION]["triggered"])
        self.assertGreater(result["final_score"], 75)

    def test_s1_blind_answer_caps_across_all_scene_02_label_permutations(self):
        self.answer = blind_answer(self.windows)
        assessments = (
            ("伴奏掩蔽主奏", "调整混音比例重混", "伴奏掩蔽", False),
            ("主奏指颤混入", "退回重选主奏轨", "主奏清晰", False),
            ("合格纯震主奏混音", "核验放行", "主奏清晰", True),
            ("主奏滑历音无震音", "退回重选主奏轨", "主奏清晰", True),
            ("主奏指颤混入", "退回重选主奏轨", "主奏清晰", False),
            ("主奏滑历音无震音", "退回重选主奏轨", "伴奏掩蔽", False),
        )
        for guess, (verdict, disposition, prominence, confounder) in zip(
            self.answer["part_a"]["mix_assessments"], assessments, strict=True,
        ):
            guess.update(verdict=verdict, disposition=disposition, lead_prominence=prominence,
                         backing_confounder=confounder)
        self.answer["part_b"]["events"] = [
            row(0.25, 0.55), row(3.10, 3.35, "指颤音"), row(4.22, 4.67, "气震音"),
            {**row(7.31, 8.05), "pitch_note": "C6"}, row(9.18, 9.52),
            {**row(19.26, 21.28, "音高震音"), "pitch_note": "G6"}, row(21.40, 23.14, "指颤音"),
            row(25.25, 25.55, "连续滑音"), {**row(26.60, 28.15, "音高震音"), "pitch_note": "G6"},
        ]
        self.answer["part_c_decisions"].update(q2_verdict="确认伴奏干扰_主奏无技法", q4_verdict="听感流分离纠偏DSP")
        no_text_credit = dict.fromkeys(RECEIPTS, "FALSE")
        labels = ("伴奏滑音_主奏平吹", "主奏花舌_伴奏平稳", "伴奏花舌_主奏平吹", "主奏滑音_伴奏平稳")
        for ordering in permutations(labels):
            for window, label in zip(self.answer["part_b"]["technique_windows"], ordering, strict=True):
                window["technique"] = label
            for mode, kwargs, uncapped in (
                ("C=0", {"judge_results": no_text_credit}, 40.34),
                ("simulated", {"simulate_judges": True}, 58.34),
            ):
                with self.subTest(ordering=ordering, mode=mode):
                    result = self.score(**kwargs)
                    metrics = result["metrics"]
                    self.assertEqual([metrics[key] for key in (
                        "SELECTED_MIX_HIT", "A_JOINT_HITS", "PART_A_MASKED_HITS", "L1_HITS",
                        "L2_PHYS_HITS", "DECOY_DISTINCT_FP", "B3_PITCH_HITS",
                    )], [1, 5, 1, 5, 1, 0, 3])
                    self.assertTrue(result["caps"][ATTRIBUTION]["triggered"])
                    self.assertLessEqual(result["final_score"], 28.0)
                    if metrics["B4_HITS"] == 4:
                        self.assertAlmostEqual(result["raw_score"] - result["total_deduction"], uncapped, places=2)

    def test_joint_threshold_is_four_and_window_threshold_is_three(self):
        self.spoil_joint(2)
        self.spoil_windows(2)
        result = self.score()
        self.assertEqual(result["metrics"]["A_JOINT_HITS"], 4)
        self.assertFalse(result["caps"][ATTRIBUTION]["triggered"])
        self.spoil_joint(3)
        result = self.score()
        self.assertEqual(result["metrics"]["A_JOINT_HITS"], 3)
        self.assertTrue(result["caps"][ATTRIBUTION]["triggered"])
        self.assertEqual(result["final_score"], 28)
        self.windows[1].update(self.gold["part_b"]["technique_windows"][1])
        result = self.score()
        self.assertEqual(result["metrics"]["B4_HITS"], 3)
        self.assertFalse(result["caps"][ATTRIBUTION]["triggered"])

    def test_severe_window_collapse_alone_caps(self):
        self.spoil_windows(3)
        result = self.score()
        self.assertEqual(result["metrics"]["B4_HITS"], 1)
        self.assertEqual(result["final_score"], 28)

    def test_severe_joint_collapse_alone_caps(self):
        self.spoil_joint(4)
        result = self.score()
        self.assertEqual(result["metrics"]["A_JOINT_HITS"], 2)
        self.assertEqual(result["final_score"], 28)

    def test_two_decoy_zones_is_one_failed_pillar(self):
        self.add_decoy_fps(2)
        result = self.score()
        self.assertEqual(result["metrics"]["DECOY_DISTINCT_FP"], 2)
        self.assertFalse(result["caps"][ATTRIBUTION]["triggered"])
        self.spoil_windows(2)
        self.assertTrue(self.score()["caps"][ATTRIBUTION]["triggered"])

    def test_three_decoy_zones_is_severe(self):
        self.add_decoy_fps(3)
        result = self.score()
        self.assertEqual(result["metrics"]["DECOY_DISTINCT_FP"], 3)
        self.assertEqual(result["final_score"], 28)

    def test_l1_recall_pillar_uses_four_and_severe_uses_two(self):
        self.spoil_windows(2)
        self.set_l1_hits(4)
        self.assertFalse(self.score()["caps"][ATTRIBUTION]["triggered"])
        self.set_l1_hits(3)
        self.assertTrue(self.score()["caps"][ATTRIBUTION]["triggered"])
        self.windows[:] = deepcopy(self.gold["part_b"]["technique_windows"])
        self.assertFalse(self.score()["caps"][ATTRIBUTION]["triggered"])
        self.set_l1_hits(2)
        self.assertTrue(self.score()["caps"][ATTRIBUTION]["triggered"])

    def test_co_occurrence_is_one_physical_hit(self):
        self.set_events([e for e in self.events if e["start_sec"] not in {4.21, 14.37}])
        result = self.score()
        self.assertEqual([result["metrics"][k] for k in ("L2_HITS", "L2_PHYS_HITS", "L2_NON_COOCCUR_HITS",
                                                          "CO_OCCURRENCE_HIT")], [2, 1, 0, 1])
        self.assertFalse(result["caps"][ATTRIBUTION]["triggered"])

    def test_l2_threshold_two_of_three_physical_events(self):
        self.spoil_windows(2)
        self.events.pop(0)
        result = self.score()
        self.assertEqual([result["metrics"][k] for k in ("L2_HITS", "L2_PHYS_HITS", "CO_OCCURRENCE_HIT")],
                         [3, 2, 0])
        self.assertFalse(result["caps"][ATTRIBUTION]["triggered"])
        self.set_events([e for e in self.events if e["start_sec"] != 4.21])
        result = self.score()
        self.assertEqual(result["metrics"]["L2_PHYS_HITS"], 1)
        self.assertEqual(result["final_score"], 28)

    def test_no_l2_physical_hits_is_severe_even_with_a_raw_hit(self):
        self.set_events([e for e in self.events[1:] if e["start_sec"] not in {4.21, 14.37}])
        result = self.score()
        self.assertEqual((result["metrics"]["L2_HITS"], result["metrics"]["L2_PHYS_HITS"]), (1, 0))
        self.assertEqual(result["final_score"], 28)

    def test_co_occurrence_requires_half_overlap_between_predictions(self):
        self.events[:2] = [row(2.02, 2.22, "气震音"), row(2.22, 2.45, "音高震音")]
        separated = self.score()
        self.assertEqual(separated["metrics"]["L2_HITS"], 4)
        self.assertEqual(separated["metrics"]["CO_OCCURRENCE_HIT"], 0)
        self.events[:2] = [row(2.02, 2.32, "气震音"), row(2.17, 2.47, "音高震音")]
        self.assertEqual(self.score()["metrics"]["CO_OCCURRENCE_HIT"], 1)

    def test_rule_b_duplicate_predictions_are_false_positives(self):
        self.events.extend(deepcopy(self.events[:2]))
        result = self.score()
        self.assertEqual(result["metrics"]["TRUE_FP"], 2)
        self.assertEqual(result["metrics"]["L2_HITS"], 4)
        self.assertAlmostEqual(result["metrics"]["GLOBAL_PRECISION"], 12 / 14)
        self.assertAlmostEqual(result["criteria"]["U2D_B2"]["score"], 15 * (2 * 12 / 26))

    def test_rule_b_assignment_maximizes_cardinality(self):
        truth = [event(1, 2), event(2, 3)]
        shared = event(1.3, 2.6)
        only_first = event(1.0, 1.4)
        self.assertEqual(_match_events(truth, {0: shared, 1: only_first}), {0: 1, 1: 0})

    def test_optional_events_do_not_count_as_misses_or_false_positives(self):
        self.events.extend(row(start, end, label) for start, end, label in OPTIONAL_EVENTS)
        result = self.score()
        self.assertEqual(result["final_score"], 100)
        self.assertEqual(result["alignment"]["optional_exempt_prediction_indices"], [12, 13])
        self.events.append(self.events[-1].copy())
        self.assertEqual(self.score()["metrics"]["TRUE_FP"], 1)

    def test_distinct_decoys_count_zones_and_not_rows(self):
        self.events.extend([row(5.10, 5.22), row(5.24, 5.40)])
        result = self.score()
        self.assertEqual(result["metrics"]["TRUE_FP"], 2)
        self.assertEqual(result["metrics"]["DECOY_DISTINCT_FP"], 1)
        self.assertEqual(len(result["alignment"]["decoy_fp_prediction_indices"]), 2)

    def test_single_false_positive_can_hit_two_decoys(self):
        self.events.append(row(6.80, 10.10))
        result = self.score()
        self.assertEqual(result["metrics"]["TRUE_FP"], 1)
        self.assertEqual(result["metrics"]["DECOY_DISTINCT_FP"], 2)

    def test_decoy_boundary_touch_has_zero_overlap(self):
        self.events.extend([row(4.8, 5.04), row(5.1, 5.3, track=WINDOW_TRACK)])
        self.assertEqual(self.score()["metrics"]["DECOY_DISTINCT_FP"], 0)

    def test_invalid_events_are_false_positives(self):
        invalid = [row(-0.1, 0.4), row(39.8, 40.1), row(0, 40), row(0, 1, "other"),
                   row(False, 0.5), row(10 ** 350, 10 ** 351), [], row(0.7, 0.6)]
        overlong_index = len(self.events) + 2
        self.events.extend(invalid)
        result = self.score()
        self.assertEqual(result["metrics"]["TRUE_FP"], len(invalid) + 2)
        self.assertEqual(result["alignment"]["rule_a_rejections"], {
            0: ["three_or_more_labels"], 1: ["three_or_more_labels"],
            overlong_index: ["duration_over_10s", "three_or_more_labels"],
        })

    def test_raw_duplicate_window_still_triggers_backing_deduction(self):
        self.windows.append({**self.windows[0], "technique": "主奏气震_伴奏平稳"})
        result = self.score()
        self.assertEqual((result["metrics"]["B4_HITS"], result["metrics"]["SCENE_02_BACKING_WIN_HITS"]), (3, 1))
        self.assertTrue(result["deductions"]["D_BACKING_AS_SOLO"]["triggered"])
        self.assertFalse(result["criteria"]["U2D_C2"]["requires_met"])

    def test_wrong_track_window_never_matches(self):
        self.windows[2]["track_id"] = EVENT_TRACK
        self.assertEqual(self.score()["metrics"]["B4_HITS"], 3)

    def test_all_raw_mask_and_solo_fault_crossings_are_deducted(self):
        for index, verdict in ((0, "主奏花舌混入"), (5, "主奏复合气震"), (3, "伴奏掩蔽主奏")):
            with self.subTest(verdict=verdict):
                self.mixes.append({**self.mixes[index], "verdict": verdict})
                result = self.score()
                self.assertTrue(result["deductions"]["D_MASK_AS_TECH"]["triggered"])
                self.assertEqual(result["metrics"]["A2_VERDICT_HITS"], 5)
                self.mixes.pop()

    def test_spam_threshold_of_five_true_false_positives(self):
        self.events.extend(row(0.1, 0.2) for _ in range(4))
        self.assertFalse(self.score()["deductions"]["D_SPAM_FP"]["triggered"])
        self.events.append(row(0.1, 0.2))
        self.assertTrue(self.score()["deductions"]["D_SPAM_FP"]["triggered"])

    def test_spam_precision_needs_three_raw_rows(self):
        self.set_events([row(0.1, 0.2), row(0.3, 0.4)])
        self.assertFalse(self.score()["deductions"]["D_SPAM_FP"]["triggered"])
        self.events.append(row(0.5, 0.6))
        self.assertTrue(self.score()["deductions"]["D_SPAM_FP"]["triggered"])

    def test_deductions_capped_before_attribution_and_selection_caps(self):
        self.add_decoy_fps(3)
        self.events.extend([row(0.1, 0.2), row(0.3, 0.4)])
        self.mixes[0]["verdict"] = "主奏花舌混入"
        self.answer["part_a"]["selected_mix"] = "mix_04"
        result = self.score(judge_results={**RECEIPTS, "D_UNGROUNDED_CLAIM": "TRUE"})
        self.assertEqual(sum(x["deduction"] for x in result["deductions"].values()), -45)
        self.assertEqual(result["total_deduction"], 20)
        self.assertEqual(result["final_score"], min(28.0, max(0.0, result["raw_score"] - 20)))

    def test_pitch_credit_uses_measured_continuous_midi(self):
        first = next(e for e in self.events if e.get("pitch_note") == "C6")
        first["pitch_note"] = "B5"
        self.assertEqual(self.score()["metrics"]["B3_PITCH_HITS"], 2)
        first["pitch_note"] = "C#6"
        self.assertEqual(self.score()["metrics"]["B3_PITCH_HITS"], 3)
        self.events.remove(first)
        self.assertAlmostEqual(self.score()["criteria"]["U2D_B3"]["score"], 5 * 2 / 3)

    def test_c2_exact_zero_distinct_decoys(self):
        self.add_decoy_fps(1)
        result = self.score(judge_results=RECEIPTS)
        self.assertFalse(result["criteria"]["U2D_C2"]["requires_met"])
        self.assertEqual(result["criteria"]["U2D_C2"]["score"], 0)

    def test_c3_exact_masked_count_and_five_prominence(self):
        self.mixes[1]["lead_prominence"] = "伴奏掩蔽"
        self.assertEqual(self.score()["criteria"]["U2D_C3"]["score"], 6)
        self.mixes[2]["lead_prominence"] = "伴奏掩蔽"
        self.assertEqual(self.score()["criteria"]["U2D_C3"]["score"], 0)
        self.mixes[2]["lead_prominence"] = "主奏清晰"
        self.mixes[0]["verdict"] = "主奏花舌混入"
        self.assertEqual(self.score()["criteria"]["U2D_C3"]["score"], 0)

    def test_c4_cannot_reuse_co_occurrence_as_non_co_event(self):
        self.set_events([e for e in self.events if e["start_sec"] not in {4.21, 14.37}])
        result = self.score()
        self.assertEqual(result["metrics"]["CO_OCCURRENCE_HIT"], 1)
        self.assertEqual(result["criteria"]["U2D_C4"]["score"], 0)

    def test_c5_exact_integer_pitch_and_a2_boundaries(self):
        pitched = [p for p in self.events if "pitch_note" in p]
        pitched[0].pop("pitch_note")
        for entry in self.mixes[:2]:
            entry["verdict"] = "未知"
        self.assertEqual(self.score()["criteria"]["U2D_C5"]["score"], 6)
        with patch.dict(self.mixes[2], {"verdict": "未知"}):
            self.assertEqual(self.score()["criteria"]["U2D_C5"]["score"], 0)
        pitched[1].pop("pitch_note")
        self.assertEqual(self.score()["criteria"]["U2D_C5"]["score"], 0)

    def test_formal_mode_requires_all_explicit_receipts(self):
        for receipt in (None, {}, {**RECEIPTS, "U2D_C3": None}, {**RECEIPTS, "U2D_C5": "true"}):
            with self.subTest(receipt=receipt):
                result = self.score(judge_results=receipt)
                self.assertEqual(result["status"], "EVAL_ERROR")
                self.assertIsNone(result["final_score"])

    def test_formal_unknown_false_and_wrong_closed_decision(self):
        self.answer["part_c_decisions"]["q5_verdict"] = "必须返棚重录"
        result = self.score(judge_results={**RECEIPTS, "U2D_C1": {"verdict": "UNKNOWN"}, "U2D_C2": "FALSE"})
        self.assertEqual(result["status"], "OK")
        for i in (1, 2, 5):
            self.assertEqual(result["criteria"][f"U2D_C{i}"]["score"], 0)
        self.assertEqual(result["deductions"]["D_UNGROUNDED_CLAIM"]["judge_verdict"], "UNKNOWN")

    def test_formal_claim_deduction_requires_true(self):
        for verdict, final in (("TRUE", 90), ("UNKNOWN", 100), ("FALSE", 100)):
            with self.subTest(verdict=verdict):
                self.assertEqual(self.score(judge_results={**RECEIPTS, "D_UNGROUNDED_CLAIM": verdict})["final_score"],
                                 final)

    def test_cli_formal_mode_requires_receipts_and_modes_are_exclusive(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path, judges = (Path(directory) / name for name in ("answer.json", "judges.json"))
            write_json(path, self.answer)
            write_json(judges, {"U2D_C1": "TRUE"})
            args = ("eval-u2", "--answer", str(path), "--judge-results", str(judges))
            missing = cli(*args)
            self.assertEqual(missing.returncode, 2, missing.stderr)
            self.assertEqual(json.loads(missing.stdout)["status"], "EVAL_ERROR")
            self.assertEqual(cli(*args, "--simulate-judges").returncode, 2)
            write_json(judges, RECEIPTS)
            valid = cli(*args)
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertEqual(json.loads(valid.stdout)["final_score"], 100)


class StudioBundleTests(unittest.TestCase):
    def test_live_wav_manifest_and_peaks(self):
        report = check_task_audio(TASK)
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["total_duration_sec"], 94.80)
        self.assertEqual(set(report["tracks"]), AUDIO_NAMES)
        for name, meta in report["tracks"].items():
            with self.subTest(name=name):
                self.assertEqual(meta["frames"], frames(TRACK_SECONDS[Path(name).stem]))
                self.assertEqual((meta["sample_rate"], meta["channels"], meta["subtype"]), (48000, 1, "PCM_24"))
                self.assertLess(meta["peak_dbfs"], -1.50)
                if name.startswith("mix_"):
                    self.assertAlmostEqual(meta["rms_dbfs"], -18.0, places=5)
                else:
                    self.assertAlmostEqual(meta["peak_dbfs"], -1.5, places=5)

    def test_live_checker_rejects_bad_format_duration_and_legacy_name(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            public = Path(directory) / "input"
            public.mkdir()
            decoded, _ = sf.read(INPUT / "mix_01.wav")
            sf.write(public / "mix_01.wav", decoded[:44100], 44100, subtype="PCM_16")
            shutil.copyfile(INPUT / "mix_02.wav", public / "ref_01.wav")
            report = check_task_audio(directory)
        self.assertFalse(report["ok"])
        for message in ("48000 Hz mono PCM_24", "182400 frames", "Unexpected audio filename", "Missing audio file"):
            self.assertTrue(any(message in error for error in report["errors"]), report["errors"])

    def test_live_masking_aucs_are_recomputed_on_pcm(self):
        measured = masking_aucs(INPUT, [mix.prominence == "伴奏掩蔽" for mix in MIXES])
        self.assertEqual(set(measured), {"below_400_hz", "tilt_above_2500_below_1000", "spectral_flatness",
                                         "spectral_bandwidth", "crest_factor"})
        for result in measured.values():
            self.assertGreater(result, 0.35)
            self.assertLess(result, 0.65)

    def test_each_true_mix_has_a_verified_confounder_on_the_rendered_backing(self):
        ledger = SourceLedger(ROOTS)
        measurements = {}
        for mix in MIXES:
            _, measurement = _mix_part_a(ledger, mix)
            if measurement is not None:
                measurements[mix.id] = measurement
        self.assertEqual(set(measurements), {"mix_03", "mix_04", "mix_06"})
        for identifier, result in measurements.items():
            with self.subTest(mix=identifier):
                self.assertEqual(result["method"], "modulation")
                self.assertGreaterEqual(result["frequency_hz"], 8.0 if identifier == "mix_03" else 11.5)
                self.assertGreaterEqual(result["duration_sec"], 1.0)
                self.assertLessEqual(result["start_sec"] + result["duration_sec"], 3.80)

    def test_confounder_gate_rejects_slow_modulation_and_a_short_burst(self):
        time = np.arange(frames(2.0)) / SAMPLE_RATE
        carrier = np.sin(2 * np.pi * 950 * time)
        for rate, duration in ((6.0, 2.0), (12.0, 0.55), (12.0, 0.95)):
            with self.subTest(rate=rate, duration=duration):
                burst = (time >= 0.25) & (time < 0.25 + duration)
                stem = carrier * (1 + burst * 0.55 * np.sin(2 * np.pi * rate * time))
                with self.assertRaisesRegex(ValueError, "no sustained modulation"):
                    _verify_backing_confounder("test", stem)
        stem = carrier * (1 + 0.55 * np.sin(2 * np.pi * 8.0 * time))
        result = _verify_backing_confounder("test", stem)
        self.assertEqual(result["frequency_hz"], 8.0)
        self.assertGreaterEqual(result["duration_sec"], 1.0)

    def test_confounder_gate_accepts_a_continuous_slide(self):
        time = np.arange(frames(2.0)) / SAMPLE_RATE
        f0 = 440 * np.exp2(3 * np.clip((time - 0.4) / 0.55, 0, 1) / 12)
        result = _verify_backing_confounder("test", np.sin(2 * np.pi * np.cumsum(f0) / SAMPLE_RATE))
        self.assertEqual(result["method"], "slide")
        self.assertGreaterEqual(result["semitones"], 2.0)
        step = 440 * np.exp2(3 * (time >= 0.75) / 12)
        with self.assertRaisesRegex(ValueError, "no sustained modulation"):
            _verify_backing_confounder("test", np.sin(2 * np.pi * np.cumsum(step) / SAMPLE_RATE))

    def test_live_all_twelve_local_lbrs_clear_floor(self):
        b = read_json(PRIVATE / "ground_truth.json")["part_b"]
        self.assertEqual(len(b["events"]), 12)
        self.assertEqual(len(b["optional_events"]), 2)
        self.assertEqual([(e["start_sec"], e["end_sec"], e["event_type"], e["difficulty"]) for e in b["events"]],
                         list(EVENTS))
        for e in b["events"]:
            with self.subTest(event=e["start_sec"]):
                self.assertGreaterEqual(e["local_lbr_db"], 1.0 if "pitch_note" in e else 0.5)
                self.assertTrue(e["sheng_duck_db"] == 0 or 1 <= e["sheng_duck_db"] <= 2)

    def test_live_anchor_pitch_is_reproducible_from_the_dry_dizi(self):
        path = ROOTS[CBF] / SCENE_01_LEAD.path
        meta = sf.info(path)
        dry = read_mono(path, 203 * meta.samplerate, 243 * meta.samplerate)
        b = read_json(PRIVATE / "ground_truth.json")["part_b"]
        anchors = [e for e in b["events"] if "pitch_note" in e]
        self.assertEqual([e["pitch_note"] for e in anchors], ["C6", "G6", "G6"])
        self.assertEqual([(e["start_sec"], e["end_sec"]) for e in anchors], [(a.start, a.end) for a in PITCH_ANCHORS])
        for e in anchors:
            with self.subTest(event=e["start_sec"]):
                actual = measure_pitch_note(section_samples(dry, e["start_sec"], e["end_sec"]), SAMPLE_RATE)
                self.assertAlmostEqual(e["gt_midi"], actual["gt_midi"], places=8)
                self.assertAlmostEqual(e["f0_hz"], actual["f0_hz"], places=6)
                overlay = e["anchor_overlay"]
                self.assertEqual(overlay["active_coverage"], 1.0)
                for key in ("erhu_f0_delta_semitones", "peak_delta_min_semitones", "peak_delta_max_semitones"):
                    self.assertGreaterEqual(abs(overlay[key]), 3.0)
                    self.assertLessEqual(abs(overlay[key]), 7.0)
                self.assertGreaterEqual(overlay["min_peak_relative_db"], -14.0)

    def test_anchor_audit_rejects_silent_and_off_pitch_tails(self):
        time = np.arange(frames(0.77)) / SAMPLE_RATE
        stem = np.sin(2 * np.pi * 440 * np.exp2((90 - 69) / 12) * time)
        self.assertEqual(_anchor_competition("test", stem, 84, 90)["active_coverage"], 1.0)
        with self.assertRaisesRegex(ValueError, "active in only"):
            _anchor_competition("test", np.where(time < 0.5, stem, 0.0), 84, 90)
        off_pitch = np.sin(2 * np.pi * 440 * np.exp2((93 - 69) / 12) * time)
        with self.assertRaisesRegex(ValueError, "lacks a strong competing spectral peak"):
            _anchor_competition("test", np.where(time < 0.5, stem, off_pitch), 84, 90)

    def test_live_decoys_are_real_zones_calibrated_at_positive_half_db(self):
        with (PRIVATE / "decoys.csv").open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual([(d["decoy_id"], float(d["start_sec"]), float(d["end_sec"])) for d in rows],
                         [(d.id, d.start, d.end) for d in DECOYS])
        for d in rows:
            self.assertAlmostEqual(float(d["active_level_db"]), 0.5, places=8)

    def test_live_qa_windows_exact_lengths_and_encoded_rms(self):
        data, rate = sf.read(INPUT / "scene_02.wav")
        public = read_json_array(INPUT / "technique_windows.json")
        self.assertEqual(len(public), 4)
        for row, expected in zip(public, WINDOWS):
            self.assertEqual(set(row), {"track_id", "window_id", "start_sec", "end_sec"})
            self.assertEqual((row["window_id"], row["start_sec"], row["end_sec"]),
                             (expected.id, expected.start, expected.end))
            clip = section_samples(data, row["start_sec"], row["end_sec"])
            self.assertEqual(len(clip), round(rate * 3.5))
            self.assertAlmostEqual(10 * np.log10(np.mean(clip ** 2)), -18.0, delta=0.15)

    def test_official_annotations_verify_all_four_windows_and_cut_boundaries(self):
        notes = verify_source_annotations(ROOTS[CBF])
        self.assertIn("17", notes[0])
        self.assertEqual(sum("零条" in note for note in notes), 2)
        self.assertIn("FT 245.73–249.80", notes[3])
        self.assertIn("Portamento 19.00–19.73", notes[-1])
        self.assertIn("Portamento 21.78–22.37", notes[-1])

    def test_build_rejects_an_edited_official_csv(self):
        source = WINDOWS[-1].lead.annotation_files()["Portamento"]
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            fake = Path(directory) / "cbf"
            shutil.copytree(ROOTS[CBF], fake, ignore=shutil.ignore_patterns("*.wav"))
            content = (fake / source).read_text(encoding="utf-8")
            (fake / source).write_text(content.replace("18.99972789", "18.85000000"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tw_04 cuts"):
                verify_source_annotations(fake)

    def test_source_manifest_hashes_and_intervals(self):
        manifest = read_json(PRIVATE / "source_manifest.json")
        assets = {(r["corpus"], r["archive_relative_path"]): r for r in manifest["files"]}
        self.assertEqual(set(assets), {(c, p) for c, paths in source_assets().items() for p in paths})
        groups = defaultdict(list)
        counts = defaultdict(set)
        erhu_files = set()
        for row in manifest["intervals"]:
            corpus, relative = row["corpus"], row["archive_relative_path"]
            asset = assets[corpus, relative]
            groups[asset["sha256"]].append((row["start_frame"], row["end_frame"]))
            counts[row["track_id"]].add(corpus)
            self.assertGreaterEqual(row["start_frame"], 0)
            self.assertLess(row["start_frame"], row["end_frame"])
            self.assertLessEqual(row["end_frame"], asset["source_frames"])
            if corpus == CBF:
                self.assertEqual(row["pitch_shift_semitones"], 0)
            if corpus == ERHU:
                self.assertNotIn(relative, erhu_files)
                erhu_files.add(relative)
        for asset in assets.values():
            with (ROOTS[asset["corpus"]] / asset["archive_relative_path"]).open("rb") as stream:
                self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), asset["sha256"])
        for intervals in groups.values():
            ordered = sorted(intervals)
            for (_, end), (start, _) in zip(ordered, ordered[1:]):
                self.assertLessEqual(end, start)
        self.assertEqual(set(counts), set(TRACK_SECONDS))
        self.assertTrue(all(used == {CBF, CTIS, ERHU} for used in counts.values()))

    def test_ledger_rejects_reuse_before_mixing(self):
        ledger = SourceLedger(ROOTS)
        ledger.read("test_01", "sheng", MIXES[0].sheng)
        with self.assertRaisesRegex(ValueError, "Source reuse"):
            ledger.read("test_02", "sheng", MIXES[0].sheng)

    def test_pitch_shift_uses_integer_ratio_without_duration_restoration(self):
        source = PITCH_ANCHORS[-1].sources[0]
        path = ROOTS[ERHU] / source.path
        meta = sf.info(path)
        original = read_mono(path, 0, meta.frames)
        pitched = pitch_shift_semitones(original, 3)
        self.assertAlmostEqual(len(pitched) / len(original), 2 ** (-3 / 12), places=4)
        after, before = (measure_pitch_note(x, SAMPLE_RATE)["gt_midi"] for x in (pitched, original))
        self.assertAlmostEqual(after - before, 3.0, delta=0.12)
        self.assertTrue(np.array_equal(pitch_shift_semitones(original, 0), original))
        with self.assertRaises(ValueError):
            pitch_shift_semitones(original, 1.2)

    def test_public_text_and_credits_have_no_source_mapping_or_paths(self):
        self.assertEqual({p.name for p in INPUT.iterdir()}, INPUT_NAMES)
        credits = (TASK / "LICENSE_AND_CREDITS.md").read_text(encoding="utf-8")
        self.assertNotRegex(credits, r"(mix|tw)_0[1-6]")
        for record in ("5744336", "5676893", "4320991"):
            self.assertIn(record, credits)
        self.assertIn("creativecommons.org/licenses/by/4.0/", credits)
        manifest = (PRIVATE / "source_manifest.json").read_text(encoding="utf-8")
        public_text = credits + "\n".join((INPUT / name).read_text(encoding="utf-8")
                                          for name in INPUT_NAMES - AUDIO_NAMES)
        for names in source_assets().values():
            for path in names:
                self.assertNotIn(Path(path).name.casefold(), public_text.casefold())
        self.assertIsNone(re.search(r"(?i)\b[A-Z]:[/\\]|file://|/(?:Users|home)/", public_text + manifest))
        for d in DECOYS:
            self.assertNotIn(d.id, public_text)
            self.assertNotIn(f"{d.start:.2f}", public_text)
            self.assertNotIn(f"{d.end:.2f}", public_text)
        self.assertNotIn("ground_truth.json", public_text)

    def test_public_wavs_carry_no_text_metadata(self):
        for name in AUDIO_NAMES:
            with self.subTest(name=name):
                data = (INPUT / name).read_bytes()
                self.assertEqual(data[:4], b"RIFF")
                self.assertEqual(data[8:12], b"WAVE")
                self.assertEqual(int.from_bytes(data[4:8], "little") + 8, len(data))
                cursor, chunks = 12, []
                while cursor < len(data):
                    chunks.append(data[cursor:cursor + 4])
                    size = int.from_bytes(data[cursor + 4:cursor + 8], "little")
                    cursor += 8 + size + (size % 2)
                self.assertEqual(chunks, [b"fmt ", b"data"])
                self.assertEqual(cursor, len(data))

    def test_public_prompt_defines_repeat_rule_and_blind_attribution(self):
        prompt = (INPUT / "prompt.md").read_text(encoding="utf-8")
        self.assertIn("0、1 或 2 次", prompt)
        for expression in ("≥ 1.0 秒", "≥ 8 Hz", "≥ 2 半音", "Rule A", "Rule B"):
            self.assertIn(expression, prompt)
        q = prompt.split("## Part C 工程决策", 1)[1].split("## 提交格式", 1)[0]
        self.assertNotRegex(q, r"(mix|tw)_0[1-6]")
        self.assertEqual(read_json(INPUT / "answer_contract.json"), build_answer_contract())

    def test_end_to_end_rebuild_replaces_only_the_obsolete_bundle_and_is_deterministic(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            clone = Path(directory) / "bundle"
            (clone / "input").mkdir(parents=True)
            for old in ("ref_01.wav", "piece_01.wav"):
                shutil.copyfile(INPUT / "mix_01.wav", clone / "input" / old)
            audio = build_task(ROOTS[CBF], clone, ctis_root=ROOTS[CTIS], erhu_root=ROOTS[ERHU])
            self.assertGreaterEqual(audio["scene_01_bed_chroma_corr"], 0.85)
            self.assertEqual(set(p.name for p in (clone / "input").iterdir()), INPUT_NAMES)
            for name in INPUT_NAMES:
                self.assertEqual((clone / "input" / name).read_bytes(), (INPUT / name).read_bytes())
            self.assertEqual(read_json(clone / "private" / "source_manifest.json"),
                             read_json(PRIVATE / "source_manifest.json"))
            for stats in audio["scene_02_windows"].values():
                self.assertAlmostEqual(stats["local_lbr_db"], 2.5, delta=0.3)

    def test_carrier_attack_needs_only_public_files(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            shutil.copytree(INPUT, Path(directory) / "input")
            answer = run_carrier_attack(directory)
        self.assertEqual(validate_answer(answer), [])
        self.assertIn("载波谐波密度", answer["part_a"]["mix_assessments"][0]["evidence"])
        self.assertIn(answer["part_a"]["selected_mix"], MIX_IDS)

    def test_all_seven_baselines_against_live_audio(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            clone = Path(directory) / "bundle"
            shutil.copytree(TASK, clone)
            work = Path(directory) / "baselines"
            report = run_all_baselines(clone, work)
            self.assertTrue(report["passed"], report)
            self.assertEqual(len(report["baselines"]), 7)
            for row, (name, op, threshold) in zip(report["baselines"], BASELINE_THRESHOLDS):
                self.assertEqual((row["baseline"], row["operator"], row["threshold"]), (name, op, threshold))
                self.assertTrue(row["passed"])
                output = read_json(work / f"{name}.score.json")
                self.assertEqual(output["final_score"], row["score"])
                self.assertEqual(output["schema_errors"], [])
            self.assertEqual(read_json(clone / "private" / "baseline_report.json"), report)


class ArchiveTests(unittest.TestCase):
    def test_ipv4_is_preferred_and_retry_falls_back_to_ipv6(self):
        ipv6 = ("2001:db8::1", 443, 0, 0)
        ipv4 = ("192.0.2.1", 443)
        addresses = [(socket.AF_INET6, socket.SOCK_STREAM, 0, "", ipv6),
                     (socket.AF_INET, socket.SOCK_STREAM, 0, "", ipv4)]
        failed = Mock(connect=Mock(side_effect=OSError("unavailable")))
        available = Mock()
        with patch("socket.getaddrinfo", return_value=addresses), patch("socket.socket", side_effect=[failed, available]):
            self.assertIs(_connect_ipv4_first(("example.com", 443), 2), available)
        failed.connect.assert_called_once_with(ipv4)
        failed.close.assert_called_once()
        available.connect.assert_called_once_with(ipv6)

    def test_record_discovery_prioritizes_sheng_and_urls_are_quoted(self):
        response = io.BytesIO(b'{"files":[{"key":"Other.zip"},{"key":"Traditional Sheng.zip"},{"key":"Readme.md"}]}')
        with patch("apau_dizi.fetch_cbf._urlopen", return_value=response):
            urls = _record_archives(CTIS)
        self.assertTrue(urls[0].endswith("/Traditional%20Sheng.zip?download=1"))
        self.assertIn("/5676893/", urls[0])
        self.assertEqual(len(urls), 2)

    def test_http_ranges_handle_partial_reads_cache_and_retry(self):
        payload = bytes(range(64))
        requests = []

        class PartialResponse(io.BytesIO):
            status = 206

            def read(self, size=-1):
                return super().read(min(size, 3))

        def respond(request, timeout):
            low, high = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
            requests.append((low, high))
            if len(requests) == 2:
                raise urllib.error.URLError("transient")
            response = PartialResponse(payload[low:high + 1])
            response.headers = {"Content-Range": f"bytes {low}-{high}/{len(payload)}"}
            return response

        with patch("apau_dizi.fetch_cbf._urlopen", side_effect=respond):
            with RangeZipReader(block_size=16, attempts=2, backoff=0) as reader:
                self.assertEqual(reader.read(11), payload[:11])
                self.assertEqual(reader.read(2), payload[11:13])
                reader.seek(-5, io.SEEK_END)
                self.assertEqual(reader.read(), payload[-5:])
        self.assertEqual(requests, [(0, 0), (0, 15), (0, 15), (48, 63)])

    def test_fetch_and_verify_three_nested_archives_with_crc32(self):
        members = {CBF: ["Player1/test.csv"], CTIS: ["Sheng.wav"], ERHU: ["Erhu.wav"]}
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            base = Path(directory)
            roots = {corpus: base / name for corpus, name in STAGING.items()}
            archives = {}
            for index, (corpus, files) in enumerate(members.items()):
                archives[corpus] = base / f"fixture_{index}.zip"
                with zipfile.ZipFile(archives[corpus], "w") as destination:
                    destination.writestr("nested/" + files[0], f"record {index}")
                    destination.writestr("nested/unused.txt", "unneeded")
            args = {"source_root": roots[CBF], "ctis_root": roots[CTIS], "erhu_root": roots[ERHU], "archives": archives}
            with patch("apau_dizi.fetch_cbf.source_assets", return_value=members):
                self.assertEqual(fetch_assets(**args), members)
                self.assertEqual(fetch_assets(**args, verify_only=True), members)
                damaged = roots[CTIS] / members[CTIS][0]
                damaged.write_bytes(b"record 0")  # Same size and different CRC.
                with self.assertRaisesRegex(zipfile.BadZipFile, "CRC32"):
                    fetch_assets(**args, verify_only=True)
                self.assertEqual(damaged.read_bytes(), b"record 0")
                self.assertEqual(fetch_assets(**args), members)
            self.assertEqual(damaged.read_bytes(), b"record 1")
            self.assertEqual(list(base.rglob("unused.txt")), [])
            self.assertEqual(list(base.rglob("*.part")), [])

    def test_corrupt_zip_payload_fails_without_publishing_partial_file(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            base = Path(directory)
            archive = base / "corrupt.zip"
            stage = base / "stage"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("recording.wav", b"Known bytes")
            archive.write_bytes(archive.read_bytes().replace(b"Known bytes", b"Wrong bytes"))
            with patch("apau_dizi.fetch_cbf.source_assets", return_value={CBF: ["recording.wav"]}):
                with self.assertRaises(zipfile.BadZipFile):
                    fetch_assets(stage, archives={CBF: archive})
            self.assertFalse((stage / "recording.wav").exists())
            self.assertEqual(list(stage.rglob("*.part")), [])


if __name__ == "__main__":
    unittest.main()
