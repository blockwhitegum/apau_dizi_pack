"""Build the locked U2-Dizi bundle from staged CBFdataset assets."""

import csv
import tempfile
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

from .audio_ops import SAMPLE_RATE, check_task_audio, export_clip
from .dizi_dsp import measure_pitch_note
from .schemas import (
    EVENT_TRACK, PITCH_CO_OCCURRENCE, TASK_TYPE, UNSAFE_REFS, WINDOW_TRACK,
    build_answer_contract, build_rubric, write_json,
)
from .u2_spec import (
    ANNOTATION_LABELS, CLIPS, DECOYS, EVENTS, PART_C, PITCH_EVENT_SPANS, REFERENCES,
    SELECTED_REF, WINDOWS, required_assets,
)
from .u2_task_text import render_credits, render_gt_report, render_prompt

_HUNDREDTH = Decimal("0.01")


@dataclass(frozen=True)
class Annotation:
    start: Decimal
    end: Decimal
    technique: str

    def overlaps(self, start, end):
        return max(self.start, start) < min(self.end, end)


def _time(value):
    return Decimal(str(value))


def _rounded(value):
    return value.quantize(_HUNDREDTH, rounding=ROUND_HALF_UP)


def _read_annotations(root, path, technique):
    annotations = []
    onset = None
    previous = Decimal("-1")
    with (root / path).open(encoding="utf-8-sig", newline="") as source:
        for line, row in enumerate(csv.reader(source), 1):
            if len(row) != 2:
                raise ValueError(f"{path}:{line} needs a timestamp and annotation marker")
            timestamp, marker = (entry.strip() for entry in row)
            try:
                timestamp = Decimal(timestamp)
            except InvalidOperation as exc:
                raise ValueError(f"{path}:{line} has an invalid timestamp") from exc
            if not timestamp.is_finite() or timestamp < 0 or timestamp < previous:
                raise ValueError(f"{path}:{line} has a non-finite, negative, or unordered timestamp")
            previous = timestamp
            if marker == f"on_{technique}" and onset is None:
                onset = timestamp
            elif marker == f"off_{technique}" and onset is not None and timestamp > onset:
                annotations.append(Annotation(onset, timestamp, technique))
                onset = None
            else:
                raise ValueError(f"{path}:{line} has an unpaired marker {marker!r}")
    if onset is not None:
        raise ValueError(f"{path} has an unclosed annotation at {onset} s")
    return annotations


def _annotations_in_clip(clip, annotations):
    start, end = _time(clip.start_sec), _time(clip.end_sec)
    contained = []
    for annotation in annotations:
        if not annotation.overlaps(start, end):
            continue
        if start <= annotation.start < annotation.end <= end:
            contained.append(annotation)
        else:
            raise ValueError(
                f"{clip.track_id} cuts a {annotation.technique} annotation "
                f"[{annotation.start}, {annotation.end}] at a slice boundary"
            )
    if not contained:
        raise ValueError(f"{clip.track_id} has no official technique annotations in its slice")
    return contained


def verify_source_annotations(source_root):
    """Verify the cut boundaries and locked labels using the official CSVs."""
    root = Path(source_root)
    missing = [path for path in required_assets() if not (root / path).is_file()]
    if missing:
        raise FileNotFoundError("Missing staged CBFdataset files: " + ", ".join(missing))
    notes = []
    parsed = {}
    for clip in CLIPS:
        for technique, path in clip.annotation_files().items():
            if path not in parsed:
                parsed[path] = _read_annotations(root, path, technique)

    reference_labels = {identifier: label for identifier, label, *_ in REFERENCES}
    for clip in CLIPS:
        annotations = [row for path in clip.annotation_files().values() for row in parsed[path]]
        contained = _annotations_in_clip(clip, annotations)
        origin = _time(clip.start_sec)
        if clip.is_reference:
            label = reference_labels[clip.track_id]
            observed_labels = {ANNOTATION_LABELS[row.technique] for row in contained}
            if label == "复合震音":
                bounds = {(row.start, row.end) for row in contained}
                if len(contained) != 2 or len(bounds) != 1 or observed_labels != PITCH_CO_OCCURRENCE:
                    raise ValueError(f"{clip.track_id} must contain a single coextensive Tremolo and Vibrato pair")
                (start, end), = bounds
                notes.append(f"`{clip.track_id}` 完整包含 Tremolo 与 Vibrato 的同起止标注 {start}–{end} s。")
            elif observed_labels != {label}:
                raise ValueError(f"Official annotations do not support the locked reference {clip.track_id}")
        elif clip.track_id == EVENT_TRACK:
            observed = Counter(
                (_rounded(row.start - origin), _rounded(row.end - origin), ANNOTATION_LABELS[row.technique])
                for row in contained
            )
            expected = Counter((_time(start), _time(end), label) for start, end, label, _ in EVENTS)
            if observed != expected:
                raise ValueError(f"piece_01 official events differ from the design: {observed - expected}, "
                                 f"missing: {expected - observed}")
            for identifier, start, end, _ in DECOYS:
                if any(row.overlaps(origin + _time(start), origin + _time(end)) for row in contained):
                    raise ValueError(f"Official annotations overlap decoy {identifier}")
            notes.append("piece_01 的 14 条事件精确对应设计表的百分之一秒时间，四个平吹诱饵区均无技法标注。")
        elif clip.track_id == WINDOW_TRACK:
            for identifier, start, end, label, _ in WINDOWS:
                low, high = origin + _time(start), origin + _time(end)
                active = [row for row in contained if row.overlaps(low, high)]
                matching = [row for row in active if ANNOTATION_LABELS[row.technique] == label]
                extra = [row for row in active if row not in matching]
                if label == "平吹无技法":
                    valid = not active
                elif label == "花舌":
                    valid = any(row.start <= low and high <= row.end for row in matching) and not extra
                else:
                    valid = bool(matching) and not extra and all(
                        low <= row.start < row.end <= high for row in matching
                    )
                    if identifier == "tw_03":
                        valid = valid and len(matching) == 2
                    elif identifier == "tw_04":
                        minimum_coverage = Decimal("0.80") * (high - low)
                        valid = valid and any(row.end - row.start >= minimum_coverage for row in matching)
                if not valid:
                    raise ValueError(f"Official annotations do not support the locked window {identifier}")
    notes.insert(0, f"逐对核验了 {len(parsed)} 个官方 CSV 的起止标记。全部 {len(CLIPS)} 条切片边界均无标注截断。")
    return notes


def _ground_truth():
    return {
        "task_type": TASK_TYPE,
        "part_a": {
            "selected_ref": SELECTED_REF,
            "unsafe_refs": sorted(UNSAFE_REFS),
            "ref_assessments": [
                {"ref_id": ref, "verdict": verdict, "disposition": disposition,
                 "modulation_rate_rank": modulation, "pitch_excursion_rank": pitch, "evidence": evidence}
                for ref, verdict, disposition, modulation, pitch, evidence in REFERENCES
            ],
        },
        "part_b": {
            "events": [
                {"track_id": EVENT_TRACK, "start_sec": start, "end_sec": end,
                 "event_type": label, "difficulty": difficulty}
                for start, end, label, difficulty in EVENTS
            ],
            "optional_events": [],
            "technique_windows": [
                {"track_id": WINDOW_TRACK, "window_id": identifier, "technique": label,
                 "dsp_trap_note": note}
                for identifier, _, _, label, note in WINDOWS
            ],
        },
        "part_c_decisions": {key: verdict for key, verdict, _ in PART_C},
        "part_c_rationales": {key.removesuffix("_verdict"): evidence for key, _, evidence in PART_C},
    }


def _build_bundle(source_root, task_dir, annotation_notes):
    input_dir, private_dir = task_dir / "input", task_dir / "private"
    input_dir.mkdir(parents=True)
    private_dir.mkdir()
    truth = _ground_truth()
    measurements = {}
    for clip in CLIPS:
        samples = export_clip(
            source_root / clip.source, input_dir / f"{clip.track_id}.wav",
            clip.start_sec, clip.end_sec, reference=clip.is_reference,
        )
        if clip.track_id != EVENT_TRACK:
            continue
        for event in truth["part_b"]["events"]:
            start, end = event["start_sec"], event["end_sec"]
            if (start, end) not in PITCH_EVENT_SPANS:
                continue
            measured = measure_pitch_note(samples[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)],
                                          SAMPLE_RATE)
            measurements[(start, end)] = measured
            event.update({key: measured[key] for key in ("pitch_note", "f0_hz", "gt_midi")})

    audio = check_task_audio(task_dir)
    if not audio["ok"]:
        raise ValueError("Generated WAV validation failed: " + "; ".join(audio["errors"]))
    windows = [
        {"track_id": WINDOW_TRACK, "window_id": identifier, "start_sec": start, "end_sec": end}
        for identifier, start, end, _, _ in WINDOWS
    ]
    write_json(input_dir / "technique_windows.json", windows)
    (input_dir / "prompt.md").write_text(render_prompt(windows), encoding="utf-8")
    write_json(input_dir / "answer_contract.json", build_answer_contract())
    write_json(private_dir / "ground_truth.json", truth)
    write_json(private_dir / "rubric.json", build_rubric())
    decoys = [
        {"track_id": EVENT_TRACK, "decoy_id": identifier, "start_sec": start, "end_sec": end,
         "active_level_db": level}
        for identifier, start, end, level in DECOYS
    ]
    with (private_dir / "decoys.csv").open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(decoys[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(decoys)
    (private_dir / "gt_report.md").write_text(
        render_gt_report(truth, audio, measurements, annotation_notes, windows, decoys), encoding="utf-8"
    )
    (task_dir / "LICENSE_AND_CREDITS.md").write_text(render_credits(), encoding="utf-8")
    return audio


def build_task(source_root, task_dir):
    """Validate before publishing any task files and return the audio check report."""
    source_root, task_dir = Path(source_root), Path(task_dir)
    annotation_notes = verify_source_annotations(source_root)
    task_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".u2-dizi-", dir=task_dir.parent) as temporary:
        prepared = Path(temporary) / "bundle"
        report = _build_bundle(source_root, prepared, annotation_notes)
        if not task_dir.exists():
            prepared.rename(task_dir)
        else:
            for source in sorted(path for path in prepared.rglob("*") if path.is_file()):
                destination = task_dir / source.relative_to(prepared)
                destination.parent.mkdir(parents=True, exist_ok=True)
                source.replace(destination)
    return report
