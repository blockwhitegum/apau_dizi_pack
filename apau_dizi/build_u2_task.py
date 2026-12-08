"""Build and audit the locked U2-Dizi v2.1 bundle from the three staged corpora."""

import csv
import hashlib
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import rfft, rfftfreq
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks, periodogram, stft, welch

from .audio_ops import (
    INPUT_NAMES, MIX_RMS_DBFS, MIX_SECONDS, PCM_STEP, PEAK_DBFS, SAMPLE_RATE, TRACK_SECONDS, apply_fades,
    check_task_audio, crossfade, dbfs, frames, gain, level, masking_aucs, normalize_peak,
    pitch_shift_semitones, read_mono, rms, section_samples, write_wav,
)
from .dizi_dsp import _ENVELOPE_RATE, _band_envelopes, _rms_envelope, autocorrelation_f0, measure_pitch_note
from .schemas import (
    EVENT_TRACK, TASK_TYPE, UNSAFE_MIXES, WINDOW_TRACK, build_answer_contract, build_rubric, write_json,
)
from .u2_spec import (
    ANNOTATION_LABELS, CBF, CTIS, DECOYS, ERHU, EVENTS, MIXES, OPTIONAL_EVENTS, PART_C, PITCH_ANCHORS,
    SCENE_01_BED, SCENE_01_LEAD, SCENE_02_BED, SELECTED_MIX, STAGING, WINDOWS, source_assets,
)
from .u2_task_text import render_credits, render_gt_report, render_prompt

_HUNDREDTH = Decimal("0.01")
_BED_JOIN = 0.25
_ERHU_JOIN = 0.08
_OVERLAY_FADE = 0.15
_ANCHOR_BAND = (700, 1700)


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


def verify_source_annotations(source_root):
    """Check full Dizi excerpt boundaries and every expected official window annotation."""
    root = Path(source_root)
    parsed = {}

    def annotations_in(source, scope, low=None, high=None, *, allow_cover=False):
        low = _time(source.start) if low is None else low
        high = _time(source.end) if high is None else high
        active = []
        for technique, path in source.annotation_files().items():
            if path not in parsed:
                parsed[path] = _read_annotations(root, path, technique)
            for row in parsed[path]:
                if row.overlaps(low, high):
                    contained = low <= row.start and row.end <= high
                    covers = allow_cover and row.start <= low < high <= row.end
                    if not (contained or covers):
                        raise ValueError(f"{scope} cuts a {row.technique} annotation at {row.start}–{row.end} s")
                    active.append(row)
        return active

    for mix in MIXES:
        observed = {row.technique for row in annotations_in(mix.lead, mix.id)}
        if observed != {mix.lead_type}:
            raise ValueError(f"{mix.id} must contain only official {mix.lead_type} annotations")

    scene = annotations_in(SCENE_01_LEAD, EVENT_TRACK)
    origin = _time(SCENE_01_LEAD.start)
    observed = Counter((_rounded(row.start - origin), _rounded(row.end - origin), ANNOTATION_LABELS[row.technique])
                       for row in scene)
    expected = Counter((_time(start), _time(end), label)
                       for start, end, label, *_ in (*EVENTS, *OPTIONAL_EVENTS))
    if observed != expected:
        raise ValueError(f"{EVENT_TRACK} official timestamps or labels differ from the locked event table")
    for decoy in DECOYS:
        if any(row.overlaps(origin + _time(decoy.start), origin + _time(decoy.end)) for row in scene):
            raise ValueError(f"An official Dizi annotation overlaps {decoy.id}")

    notes = []
    for window in WINDOWS:
        annotations_in(window.lead, f"{window.id} phrase")
        low = _time(window.lead.start) + 1
        high = _time(window.lead.end) - 1
        # A continuous FT annotation contains the entire QA window. Its full
        # onset/offset remain audible inside the longer 5.50 s phrase.
        covering = bool(window.annotations and window.annotations[0][0] == "FT")
        active = annotations_in(window.lead, window.id, low, high, allow_cover=covering)
        actual = Counter((row.technique, _rounded(row.start), _rounded(row.end)) for row in active)
        expected = Counter((label, _time(start), _time(end)) for label, start, end in window.annotations)
        if actual != expected or (covering and not any(row.start <= low and high <= row.end for row in active)):
            raise ValueError(f"{window.id} official CSV annotations differ from the locked window")
        details = "、".join(f"{label} {start:.2f}–{end:.2f} s" for label, start, end in window.annotations)
        notes.append(f"`{window.id}` 官方标注为 {details or '零条'}。")
    return [
        f"逐对核验 {len(parsed)} 个官方 CSV。六条候选主奏与四段 5.50 秒乐句完整保留其相交标注。",
        "连续母带有 12 条必报与 2 条豁免事件。四处诱饵的竹笛声部均无官方技法标注。",
        *notes,
    ]


class SourceLedger:
    """Track and hash the original half-open sample intervals supplied to the build."""

    def __init__(self, roots):
        self.roots = roots
        self.files = {}
        self.by_hash = defaultdict(list)
        self.intervals = []
        for corpus, paths in source_assets().items():
            for relative in paths:
                path = roots[corpus] / relative
                if not path.is_file():
                    raise FileNotFoundError(f"Missing staged {corpus} member {relative}")
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                self.files[corpus, relative] = {"corpus": corpus, "archive_relative_path": relative,
                                                "size_bytes": path.stat().st_size, "sha256": digest}
                if relative.endswith(".csv"):
                    continue
                info = sf.info(path)
                self.files[corpus, relative].update(sample_rate=info.samplerate, source_frames=info.frames)

    def read(self, track, role, source):
        entry = self.files[source.corpus, source.path]
        rate = entry["sample_rate"]
        start = round(source.start * rate)
        end = entry["source_frames"] if source.end is None else round(source.end * rate)
        if source.corpus == CBF and source.semitones:
            raise ValueError("CBFdataset lead audio must stay at its original pitch")
        reservations = self.by_hash[entry["sha256"]]
        for before in reservations:
            if max(start, before["start_frame"]) < min(end, before["end_frame"]):
                raise ValueError(f"Source reuse: {source.path} in {before['track_id']} and {track}")
        use = {
            "track_id": track, "role": role, "corpus": source.corpus, "archive_relative_path": source.path,
            "start_frame": start, "end_frame": end, "start_sec": start / rate, "end_sec": end / rate,
            "pitch_shift_semitones": source.semitones,
        }
        reservations.append(use)
        self.intervals.append(use)
        samples = read_mono(self.roots[source.corpus] / source.path, start, end)
        return pitch_shift_semitones(samples, source.semitones) if source.semitones else samples

    def manifest(self):
        return {
            "version": "2.1",
            "interval_convention": "Half-open original frames, including the full reserved pre-shift trim margin.",
            "staging_roots": STAGING,
            "files": list(self.files.values()),
            "intervals": self.intervals,
        }


def _cut_for_join(parts, length, join, trim_fraction=0):
    """Reserve proportionate audible lengths for all excerpts, including join handles."""
    sizes = np.array([len(part) for part in parts])
    target = length + frames(join) * (len(parts) - 1)
    if target > sizes.sum():
        raise ValueError("The recorded takes are too short for the requested join")
    ends = np.rint(np.cumsum(sizes) * target / sizes.sum()).astype(int)
    portions = np.diff(ends, prepend=0)
    offsets = np.rint((sizes - portions) * trim_fraction).astype(int)
    return crossfade([part[off:off + used] for part, off, used in zip(parts, offsets, portions)], join)


def _envelope_peak(envelope):
    hz, power = periodogram(envelope, fs=_ENVELOPE_RATE, window="hann", nfft=8 * _ENVELOPE_RATE,
                            detrend="linear", scaling="spectrum")
    band = (hz >= 3) & (hz <= 45)
    hz, power = hz[band], power[band]
    peak = int(np.argmax(power))
    rate = hz[peak]
    near = np.abs(hz - rate) <= 1.25 * _ENVELOPE_RATE / len(envelope)
    concentration = power[near].sum() / max(power.sum(), 1e-20)
    depth = np.sqrt(2 * power[peak]) / max(envelope.mean(), 1e-10)
    return rate, concentration, depth


def _backing_modulation(backing):
    """Confirm a spectral peak against at least one second of regularly spaced, audible pulses."""
    if len(backing) < SAMPLE_RATE:
        return None
    stride = SAMPLE_RATE // _ENVELOPE_RATE
    hz, times, spectrum = stft(backing, fs=SAMPLE_RATE, nperseg=frames(0.03),
                               noverlap=frames(0.03) - stride, boundary=None, padded=False)
    bands = _band_envelopes(hz, np.abs(spectrum) ** 2)
    envelopes = [(0.0, _rms_envelope(backing, SAMPLE_RATE)), *((times[0], band) for band in bands)]
    backing_rms = rms(backing)
    candidates = []
    for origin, envelope in envelopes:
        smoothed = uniform_filter1d(envelope, size=3)
        prominence = max(0.06 * backing_rms, 0.10 * np.percentile(smoothed, 90))
        pulses, stats = find_peaks(smoothed, distance=_ENVELOPE_RATE // 45, prominence=prominence)
        pulses = pulses[stats["prominences"] >= 0.10 * smoothed[pulses]]
        stops = np.searchsorted(pulses, pulses + _ENVELOPE_RATE)
        for index, end in enumerate(stops):
            if end == len(pulses):
                break
            start = pulses[index]
            duration = (pulses[end] - start) / _ENVELOPE_RATE
            cadence = (end - index) / duration
            gaps = np.diff(pulses[index:end + 1])
            typical = np.median(gaps)
            if not 8 <= cadence <= 45 or gaps.min() < 0.60 * typical or gaps.max() > 1.45 * typical:
                continue
            run = envelope[start:pulses[end] + 1]
            carrier_level = run.mean()
            if carrier_level < 0.08 * backing_rms:
                continue
            rate, concentration, depth = _envelope_peak(run)
            if (rate >= 8 and abs(rate - cadence) <= max(1.0, 0.10 * cadence)
                    and concentration >= 0.30 and depth >= 0.10):
                strength = concentration * depth * carrier_level
                candidates.append((strength, origin + start / _ENVELOPE_RATE, duration, rate))
    if candidates:
        _, start, duration, rate = max(candidates)
        return {"method": "modulation", "start_sec": float(start), "duration_sec": float(duration),
                "frequency_hz": float(rate)}
    return None


def _backing_slide(backing):
    """Require a continuous voiced glide with a net displacement of at least two semitones."""
    times, f0 = autocorrelation_f0(backing, SAMPLE_RATE)
    midi = 69 + 12 * np.log2(f0 / 440)
    for width in (13, 21, 31, 51, 76, 101):
        if len(midi) < width:
            break
        contours = np.lib.stride_tricks.sliding_window_view(midi, width)
        steps = np.abs(np.diff(contours, axis=1))
        displacement = np.abs(contours[:, -1] - contours[:, 0])
        glides = ((displacement >= 2.0) & (displacement >= 0.85 * steps.sum(axis=1))
                  & (steps.max(axis=1) <= 0.45) & ((steps >= 0.04).sum(axis=1) >= 6))
        if glides.any():
            start = int(np.argmax(np.where(glides, displacement, 0.0)))
            return {"method": "slide", "start_sec": float(times[start]),
                    "duration_sec": float(times[start + width - 1] - times[start]),
                    "semitones": float(displacement[start])}
    return None


def _verify_backing_confounder(identifier, backing):
    measurement = _backing_modulation(backing) or _backing_slide(backing)
    if measurement is None:
        raise ValueError(f"{identifier} backing has no sustained modulation ≥ 8 Hz or continuous slide ≥ 2 semitones")
    return measurement


def _mix_part_a(ledger, mix):
    n = frames(MIX_SECONDS)
    lead = apply_fades(ledger.read(mix.id, "lead", mix.lead)[:n])
    sheng = ledger.read(mix.id, "sheng", mix.sheng)
    if len(sheng) < n:
        raise ValueError(f"{mix.id} needs a longer pre-shift Sheng slice")
    offset = round((len(sheng) - n) * mix.sheng_trim_fraction)
    backing = level(apply_fades(sheng[offset:offset + n]), mix.sheng_weight)
    for index, (weight, sources) in enumerate(mix.erhu_groups, 1):
        parts = [ledger.read(mix.id, f"erhu_group_{index}", source) for source in sources]
        if mix.erhu_take_gains:
            take_gains = mix.erhu_take_gains[index - 1]
            parts = [part * take_gain for part, take_gain in zip(parts, take_gains, strict=True)]
        excerpt = (_cut_for_join(parts, n, _ERHU_JOIN, trim_fraction=mix.erhu_trim_fraction)
                   if len(parts) > 1 else parts[0][:n])
        if len(excerpt) != n:
            raise ValueError(f"{mix.id} needs a full-length Erhu accompaniment")
        backing += level(apply_fades(excerpt), weight)
    backing = level(backing, rms(lead) / gain(mix.lbr))
    measurement = _verify_backing_confounder(mix.id, backing) if mix.confounder else None
    return level(lead + backing, gain(MIX_RMS_DBFS)), measurement


def _bed(ledger, track, sources):
    parts = [ledger.read(track, "sheng_bed", source) for source in sources]
    return _cut_for_join(parts, frames(TRACK_SECONDS[track]), _BED_JOIN, trim_fraction=0.25)


def _place(samples, length, fade_seconds, alignment=0.5):
    excerpt = apply_fades(samples[:length], fade_seconds)
    offset = round((length - len(excerpt)) * alignment)
    return np.pad(excerpt, (offset, length - len(excerpt) - offset))


def _overlay(ledger, track, role, sources, length, *, span_short_groups=False):
    groups = []
    for corpus, side in ((CTIS, 1.0), (ERHU, 0.0)):
        parts = [ledger.read(track, role, source) for source in sources if source.corpus == corpus]
        if not parts:
            continue
        joined = crossfade(parts, _ERHU_JOIN) if len(parts) > 1 else parts[0]
        alignment = side if span_short_groups else 0.5
        groups.append(level(_place(joined, length, _OVERLAY_FADE, alignment), 1.0))
    return np.sum(groups, axis=0)


def _anchor_competition(identifier, stem, lead_midi, erhu_midi):
    """Audit activity and competing pitch through the crossfade and all the way to the edges."""
    block_count = (len(stem) + frames(0.005) - 1) // frames(0.005)
    activity_floor = 0.01 * rms(stem)
    active = sum(rms(block) > activity_floor for block in np.array_split(stem, block_count))
    if active != block_count:
        raise ValueError(f"{identifier} overlay is active in only {active}/{block_count} blocks")

    erhu_delta = erhu_midi - lead_midi
    if not 3.0 <= abs(erhu_delta) <= 7.0:
        raise ValueError(f"{identifier} Erhu F0 is {erhu_delta:+.3f} semitones from the Dizi")

    width, fft_size = frames(0.04), 16384
    last_start = len(stem) - width
    count = (last_start + frames(0.01) - 1) // frames(0.01) + 1
    starts = np.linspace(0, last_start, count, dtype=int)
    segments = np.lib.stride_tricks.sliding_window_view(stem, width)[starts]
    magnitude = np.abs(rfft(segments * np.hanning(width), n=fft_size))
    hz = rfftfreq(fft_size, 1 / SAMPLE_RATE)
    delta = 69 + 12 * np.log2(hz[1:-1] / 440) - lead_midi
    signed = delta * np.sign(erhu_delta)
    band = (signed >= 3.0) & (signed <= 7.0)
    peaks = (magnitude[:, 1:-1] > magnitude[:, :-2]) & (magnitude[:, 1:-1] >= magnitude[:, 2:])
    candidates = np.where(peaks & band, magnitude[:, 1:-1], 0)
    bins = np.argmax(candidates, axis=1) + 1
    rows = np.arange(count)
    peak = candidates[rows, bins - 1]
    relative = peak / magnitude.max(axis=1)
    if np.any(relative < gain(-14)):
        raise ValueError(f"{identifier} lacks a strong competing spectral peak 3–7 semitones away throughout")

    left, right = magnitude[rows, bins - 1], magnitude[rows, bins + 1]
    offset = 0.5 * (left - right) / (left - 2 * peak + right)
    deltas = 69 + 12 * np.log2((bins + offset) * hz[1] / 440) - lead_midi
    if np.any((np.abs(deltas) < 3.0) | (np.abs(deltas) > 7.0)):
        raise ValueError(f"{identifier} competing spectral peak leaves the 3–7 semitone interval")
    return {
        "active_coverage": active / block_count,
        "erhu_f0_delta_semitones": erhu_delta,
        "peak_delta_median_semitones": float(np.median(deltas)),
        "peak_delta_min_semitones": float(deltas.min()),
        "peak_delta_max_semitones": float(deltas.max()),
        "min_peak_relative_db": dbfs(float(relative.min())),
    }


def _anchor_overlay(ledger, anchor, lead_midi):
    length = frames(anchor.end) - frames(anchor.start)
    parts = [level(ledger.read(EVENT_TRACK, anchor.id, source), 1.0) for source in anchor.sources]
    stem = apply_fades(_cut_for_join(parts, length, _ERHU_JOIN, trim_fraction=0.25))
    erhu_midi = measure_pitch_note(parts[0], SAMPLE_RATE)["gt_midi"]
    return stem, _anchor_competition(anchor.id, stem, lead_midi, erhu_midi)


def _band_relative_db(overlay, lead):
    hz, spectra = welch(np.stack((overlay, lead)), fs=SAMPLE_RATE, nperseg=8192)
    band = (hz >= _ANCHOR_BAND[0]) & (hz <= _ANCHOR_BAND[1])
    overlay_power, lead_power = spectra[:, band].sum(axis=1)
    return float(10 * np.log10(overlay_power / lead_power))


def _chroma_similarity(lead, bed):
    """Cosine correlation of octave-folded, 100–8000 Hz power profiles."""
    colors = []
    for samples in (lead, bed):
        hz, power = welch(samples, fs=SAMPLE_RATE, nperseg=8192)
        audible = (hz >= 100) & (hz <= 8000)
        pitch_class = np.rint(69 + 12 * np.log2(hz[audible] / 440)).astype(int) % 12
        chroma = np.bincount(pitch_class, weights=power[audible], minlength=12)
        colors.append(chroma / np.linalg.norm(chroma))
    return float(np.dot(*colors))


def _duck(gain_envelope, lead, bed, overlay, start, end, threshold):
    window = slice(frames(start), frames(end))
    signal, accompaniment, other = lead[window], bed[window], overlay[window]
    for amount in (0.0, 1.0, 1.25, 1.5, 1.75, 2.0):
        if dbfs(rms(signal) / rms(accompaniment * gain(-amount) + other)) >= threshold + 0.01:
            break
    else:
        raise ValueError(f"Sheng ducking up to 2 dB cannot preserve the lead at {start:.2f}–{end:.2f} s")
    if amount:
        lo, hi = window.start, window.stop
        ramp_length = frames(_OVERLAY_FADE)
        ramp = np.sin(np.linspace(0, np.pi / 2, ramp_length)) ** 2
        shape = np.concatenate((ramp, np.ones(hi - lo), ramp[::-1]))
        region = slice(lo - ramp_length, hi + ramp_length)
        gain_envelope[region] = np.minimum(gain_envelope[region], 1 - (1 - gain(-amount)) * shape)
    return amount


def _scene_01(ledger, truth):
    lead = ledger.read(EVENT_TRACK, "lead", SCENE_01_LEAD)
    anchors = {(anchor.start, anchor.end): anchor for anchor in PITCH_ANCHORS}
    for event in truth["part_b"]["events"]:
        span = event["start_sec"], event["end_sec"]
        if span in anchors:
            pitch = measure_pitch_note(section_samples(lead, *span), SAMPLE_RATE)
            event.update({key: pitch[key] for key in ("gt_midi", "f0_hz", "pitch_note")})

    sheng = _bed(ledger, EVENT_TRACK, SCENE_01_BED)
    chroma = _chroma_similarity(lead, sheng)
    if chroma < 0.85:
        raise ValueError(f"Sheng bed chroma correlation {chroma:.4f} is below 0.85")
    sheng = level(sheng, rms(lead) / gain(3.0))
    overlay = np.zeros_like(lead)
    decoys = []
    for decoy in DECOYS:
        window = slice(frames(decoy.start), frames(decoy.end))
        confounder = _overlay(ledger, EVENT_TRACK, decoy.id, decoy.sources, window.stop - window.start,
                              span_short_groups=decoy.id == "decoy_04")
        overlay[window] = level(confounder, rms(lead[window]) * gain(0.5))
        decoys.append({"track_id": EVENT_TRACK, "decoy_id": decoy.id, "start_sec": decoy.start,
                       "end_sec": decoy.end, "active_level_db": dbfs(rms(overlay[window]) / rms(lead[window]))})

    for event in truth["part_b"]["events"]:
        span = event["start_sec"], event["end_sec"]
        if span in anchors:
            anchor = anchors[span]
            stem, stats = _anchor_overlay(ledger, anchor, event["gt_midi"])
            window = slice(frames(anchor.start), frames(anchor.end))
            overlay[window] = level(stem, rms(lead[window]) * gain(-2.0))
            event.update(anchor_overlay={"id": anchor.id, **stats},
                         overlay_band_relative_db=_band_relative_db(overlay[window], lead[window]))

    envelope = np.ones_like(lead)
    ducked = {}
    for start, end in sorted({(row[0], row[1]) for row in EVENTS}):
        threshold = 1.0 if (start, end) in anchors else 0.5
        ducked[start, end] = _duck(envelope, lead, sheng, overlay, start, end, threshold)
    backing = sheng * envelope + overlay
    for event in truth["part_b"]["events"]:
        span = event["start_sec"], event["end_sec"]
        lbr = dbfs(rms(section_samples(lead, *span)) / rms(section_samples(backing, *span)))
        if lbr < (1.0 if span in anchors else 0.5):
            raise ValueError(f"Dizi local LBR is too low at {span}: {lbr:.3f} dB")
        event.update(local_lbr_db=lbr, sheng_duck_db=ducked[span])
    return normalize_peak(apply_fades(lead + backing)), decoys, chroma


def _scene_02(ledger):
    sheng = apply_fades(_bed(ledger, WINDOW_TRACK, SCENE_02_BED))
    phrase_mix = np.zeros_like(sheng)
    bed_outside = sheng.copy()
    measurements = {}
    margin = frames(1)
    transition = np.sin(np.linspace(0, np.pi / 2, margin)) ** 2
    for window in WINDOWS:
        begin, end = frames(window.start - 1), frames(window.end + 1)
        center = slice(margin, end - begin - margin)
        lead = apply_fades(ledger.read(WINDOW_TRACK, window.id, window.lead)[:end - begin], 0.25)
        backing = sheng[begin:end].copy()
        if window.sources:
            over = _overlay(ledger, WINDOW_TRACK, window.id, window.sources, center.stop - center.start)
            ratio = 0.55 if window.label == "主奏花舌_伴奏平稳" else 1.40
            backing[center] += level(over, ratio * rms(backing[center]))
        lead *= gain(2.5) * rms(backing[center]) / rms(lead[center])
        measured_lbr = dbfs(rms(lead[center]) / rms(backing[center]))
        transition_mask = np.concatenate((transition, np.ones(center.stop - center.start), transition[::-1]))
        phrase_gain = gain(MIX_RMS_DBFS) / rms(lead[center] + backing[center])
        phrase_mix[begin:end] = (lead + backing * transition_mask) * phrase_gain
        bed_outside[begin:end] *= 1 - transition_mask
        measurements[window.id] = {"local_lbr_db": measured_lbr}

    # Solve for one bed gain outside the QA windows to hit the master ceiling.
    # Inside them the calibrated phrase has full weight and its RMS stays fixed.
    ceiling = gain(PEAK_DBFS) - PCM_STEP
    if np.max(np.abs(phrase_mix)) >= ceiling:
        raise ValueError("A calibrated scene_02 phrase already exceeds the master ceiling")
    active = np.abs(bed_outside) > 1e-12
    limits = (ceiling - np.sign(bed_outside[active]) * phrase_mix[active]) / np.abs(bed_outside[active])
    final = phrase_mix + float(np.min(limits)) * bed_outside
    return final, measurements


def _ground_truth():
    return {
        "task_type": TASK_TYPE,
        "part_a": {
            "selected_mix": SELECTED_MIX, "unsafe_mixes": sorted(UNSAFE_MIXES),
            "mix_assessments": [
                {"mix_id": mix.id, "verdict": mix.verdict, "disposition": mix.disposition,
                 "lead_prominence": mix.prominence, "backing_confounder": mix.confounder, "evidence": mix.evidence}
                for mix in MIXES
            ],
        },
        "part_b": {
            "events": [
                {"track_id": EVENT_TRACK, "start_sec": start, "end_sec": end, "event_type": label, "difficulty": level}
                for start, end, label, level in EVENTS
            ],
            "optional_events": [
                {"track_id": EVENT_TRACK, "start_sec": start, "end_sec": end, "event_type": label}
                for start, end, label in OPTIONAL_EVENTS
            ],
            "technique_windows": [
                {"track_id": WINDOW_TRACK, "window_id": window.id, "technique": window.label,
                 "dsp_trap_note": window.evidence}
                for window in WINDOWS
            ],
        },
        "part_c_decisions": {key: verdict for key, verdict, _ in PART_C},
        "part_c_rationales": {key.removesuffix("_verdict"): evidence for key, _, evidence in PART_C},
    }


def _build_bundle(roots, task, annotations):
    public, private = task / "input", task / "private"
    public.mkdir(parents=True)
    private.mkdir()
    source = SourceLedger(roots)
    truth = _ground_truth()
    backing_confounders = {}
    for mix in MIXES:
        samples, measurement = _mix_part_a(source, mix)
        if measurement is not None:
            backing_confounders[mix.id] = measurement
        write_wav(public / f"{mix.id}.wav", samples)
    scene, decoys, chroma = _scene_01(source, truth)
    write_wav(public / f"{EVENT_TRACK}.wav", scene)
    scene, window_stats = _scene_02(source)
    scene_path = public / f"{WINDOW_TRACK}.wav"
    write_wav(scene_path, scene)

    audio = check_task_audio(task)
    if not audio["ok"]:
        raise ValueError("Generated WAV validation failed: " + "; ".join(audio["errors"]))
    auc = masking_aucs(public, [mix.prominence == "伴奏掩蔽" for mix in MIXES])
    if any(not 0.35 < value < 0.65 for value in auc.values()):
        raise ValueError(f"Part A masking AUC gate failed: {auc}")
    encoded, _ = sf.read(scene_path)
    for window in WINDOWS:
        stats = window_stats[window.id]
        stats["rms_dbfs"] = dbfs(rms(section_samples(encoded, window.start, window.end)))
        if abs(stats["rms_dbfs"] - MIX_RMS_DBFS) > 0.15 or abs(stats["local_lbr_db"] - 2.5) > 0.3:
            raise ValueError(f"{window.id} calibration failed: {stats}")
    audio.update(masking_auc=auc, backing_confounders=backing_confounders,
                 scene_01_bed_chroma_corr=chroma, scene_02_windows=window_stats)
    audio["scene_01_min_local_lbr_db"] = min(event["local_lbr_db"] for event in truth["part_b"]["events"])

    public_windows = [{"track_id": WINDOW_TRACK, "window_id": w.id, "start_sec": w.start, "end_sec": w.end}
                      for w in WINDOWS]
    write_json(public / "technique_windows.json", public_windows)
    write_json(public / "answer_contract.json", build_answer_contract())
    (public / "prompt.md").write_text(render_prompt(public_windows), encoding="utf-8")
    if {path.name for path in public.iterdir()} != INPUT_NAMES:
        raise ValueError("The public input contains unexpected or missing files")
    manifest = source.manifest()
    write_json(private / "source_manifest.json", manifest)
    write_json(private / "ground_truth.json", truth)
    write_json(private / "rubric.json", build_rubric())
    with (private / "decoys.csv").open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(decoys[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(decoys)
    (private / "gt_report.md").write_text(
        render_gt_report(truth, audio, annotations, manifest, decoys), encoding="utf-8"
    )
    (task / "LICENSE_AND_CREDITS.md").write_text(render_credits(), encoding="utf-8")
    return audio


def build_task(source_root="staging_cbf", task_dir="u2_dizi_qa", *, ctis_root="staging_ctis", erhu_root="staging_erhupt"):
    """Publish a complete bundle only after its audio and source checks pass."""
    task_dir = Path(task_dir).resolve()
    roots = {CBF: Path(source_root), CTIS: Path(ctis_root), ERHU: Path(erhu_root)}
    if any(task_dir == root.resolve() or task_dir in root.resolve().parents for root in roots.values()):
        raise ValueError("The output directory cannot contain the staged sources")
    annotations = verify_source_annotations(roots[CBF])
    task_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".u2-dizi-", dir=task_dir.parent) as temporary:
        prepared = Path(temporary) / "bundle"
        backup = Path(temporary) / "previous"
        report = _build_bundle(roots, prepared, annotations)
        if task_dir.exists():
            task_dir.rename(backup)
        try:
            prepared.rename(task_dir)
        except OSError:
            if backup.exists():
                backup.rename(task_dir)
            raise
    return report
