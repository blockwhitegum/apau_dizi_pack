"""Offline, signal-only bamboo flute analysis for the classical DSP baseline."""

import json
from dataclasses import dataclass, fields
from math import floor, isfinite, log2
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import welch

from .audio_ops import SAMPLE_RATE, resample
from .schemas import EVENT_TRACK, Q2_EVENT_SPANS, Q2_WINDOW_ID, REF_IDS, REF_VERDICTS, WINDOW_TRACK

_F0_RATE = 10000
_ENVELOPE_RATE = 200
_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def autocorrelation_f0(samples, sample_rate):
    """Estimate F0 on 40 ms frames, spaced 10 ms apart, with a voiced mask."""
    samples = resample(np.asarray(samples, dtype=np.float64), sample_rate, _F0_RATE)
    width, hop = 400, 100
    if len(samples) < width:
        return np.empty(0), np.empty(0)
    frames = np.lib.stride_tricks.sliding_window_view(samples, width)[::hop]
    centered = frames - frames.mean(axis=1, keepdims=True)
    energy = np.pad(np.cumsum(centered ** 2, axis=1), ((0, 0), (1, 0)))
    rms = np.sqrt(energy[:, -1] / width)

    min_lag = int(_F0_RATE / 2500)
    max_lag = int(np.ceil(_F0_RATE / 220))
    lags = np.arange(max_lag + 2)
    fft_size = next_fast_len(2 * width - 1)
    spectrum = rfft(centered, n=fft_size, axis=1)
    correlation = irfft(np.abs(spectrum) ** 2, n=fft_size, axis=1)[:, :len(lags)]
    overlap_energy = energy[:, width - lags] * (energy[:, -1:] - energy[:, lags])
    correlation /= np.sqrt(np.maximum(overlap_energy, 1e-24))

    lag_slice = correlation[:, min_lag:max_lag + 1]
    peaks = (lag_slice > correlation[:, min_lag - 1:max_lag]) & (
        lag_slice >= correlation[:, min_lag + 1:max_lag + 2]
    )
    strongest = np.max(np.where(peaks, lag_slice, 0.0), axis=1, keepdims=True)
    candidates = peaks & (lag_slice >= np.maximum(0.65, 0.88 * strongest))
    voiced = candidates.any(axis=1) & (rms > max(1e-5, 0.06 * np.percentile(rms, 90)))
    frame_ids = np.flatnonzero(voiced)
    lag = min_lag + candidates[frame_ids].argmax(axis=1)

    left = correlation[frame_ids, lag - 1]
    center = correlation[frame_ids, lag]
    right = correlation[frame_ids, lag + 1]
    shift = 0.5 * (left - right) / (left - 2 * center + right)
    frequency = np.full(len(frames), np.nan)
    frequency[frame_ids] = _F0_RATE / (lag + shift)
    times = (np.arange(len(frames)) * hop + width / 2) / _F0_RATE
    return times, frequency


def measure_pitch_note(samples, sample_rate):
    """Return the median voiced F0, its continuous MIDI value, and a display note."""
    _, pitch = autocorrelation_f0(samples, sample_rate)
    voiced = pitch[np.isfinite(pitch)]
    if len(voiced) < 3:
        raise ValueError("Too few voiced frames to measure the sustained note")
    fundamental = float(np.median(voiced))
    midi = 69 + 12 * log2(fundamental / 440.0)
    nearest = round(midi)
    return {
        "pitch_note": f"{_NOTE_NAMES[nearest % 12]}{nearest // 12 - 1}",
        "f0_hz": fundamental,
        "gt_midi": midi,
        "offset_cents": round((midi - nearest) * 100, 2),
        "voiced_frames": len(voiced),
        "analysis_frames": len(pitch),
    }


def _correct_octave_errors(times, pitch):
    """Suppress brief octave jumps from autocorrelation choosing a different harmonic."""
    voiced = np.isfinite(pitch)
    if not voiced.any():
        return pitch
    cents = 1200 * np.log2(pitch[voiced] / 440)
    contour = np.interp(times, times[voiced], cents)
    local = median_filter(contour, size=41, mode="nearest")[voiced]
    offset = cents - local
    octave_error = np.abs(np.abs(offset) - 1200) <= 125
    corrected = pitch.copy()
    corrected[voiced] /= np.exp2(np.sign(offset) * octave_error)
    return corrected


def _rms_envelope(samples, sample_rate):
    if sample_rate % _ENVELOPE_RATE:
        samples = resample(samples, sample_rate, SAMPLE_RATE)
        sample_rate = SAMPLE_RATE
    block_size = sample_rate // _ENVELOPE_RATE
    blocks = samples[:len(samples) // block_size * block_size].reshape(-1, block_size)
    return np.sqrt(np.mean(blocks ** 2, axis=1))


def _modulation(values, rate, lower, upper):
    if len(values) < rate // 3:
        return 0.0, 0.0
    frequencies, energy = welch(
        values, fs=rate, nperseg=min(len(values), rate), detrend="linear"
    )
    band = (frequencies >= lower) & (frequencies <= upper)
    band_hz, power = frequencies[band], energy[band]
    if not len(power) or power.sum() <= 1e-20:
        return 0.0, 0.0
    peak = int(np.argmax(power))
    concentration = power[max(peak - 1, 0):peak + 2].sum() / power.sum()
    return float(band_hz[peak]), float(concentration)


@dataclass(frozen=True)
class AcousticFeatures:
    rms: float
    am_depth: float
    am_peak_hz: float
    am_concentration: float
    f0_cent_span: float
    f0_cent_std: float
    f0_cent_slope: float
    f0_step_fraction: float
    fm_peak_hz: float
    fm_concentration: float
    voiced_fraction: float
    breath_energy_ratio: float

    def evidence(self):
        return (
            f"AM 深度 {self.am_depth:.2f}，AM 峰 {self.am_peak_hz:.1f} Hz，"
            f"F0 跨度 {self.f0_cent_span:.0f} cents，FM 峰 {self.fm_peak_hz:.1f} Hz，"
            f">4 kHz 能量比 {self.breath_energy_ratio:.3f}。"
        )


class DiziAnalyzer:
    def __init__(self, samples, sample_rate):
        self.samples = np.asarray(samples, dtype=np.float64)
        self.sample_rate = sample_rate
        self.duration = len(self.samples) / sample_rate
        self.times, pitch = autocorrelation_f0(self.samples, sample_rate)
        self.f0 = _correct_octave_errors(self.times, pitch)
        self.envelope = _rms_envelope(self.samples, sample_rate)

    @classmethod
    def from_wav(cls, path):
        frames, sample_rate = sf.read(path, dtype="float64", always_2d=True)
        return cls(frames.mean(axis=1), sample_rate)

    def features(self, start=0.0, end=None):
        if end is None:
            end = self.duration
        samples = self.samples[round(start * self.sample_rate):round(end * self.sample_rate)]
        envelope = self.envelope[round(start * _ENVELOPE_RATE):round(end * _ENVELOPE_RATE)]
        rms = float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0
        depth = 0.0
        if len(envelope):
            strong = envelope[envelope > 0.18 * np.percentile(envelope, 95)]
            if len(strong):
                quiet, loud = np.percentile(strong, [10, 90])
                depth = float((loud - quiet) / (loud + quiet))
        am_hz, am_strength = _modulation(envelope, _ENVELOPE_RATE, 3, 45)

        indices = (self.times >= start) & (self.times < end)
        pitch = self.f0[indices]
        voiced = np.isfinite(pitch)
        voiced_fraction = float(np.mean(voiced)) if len(pitch) else 0.0
        span = cent_std = slope = steps = fm_hz = fm_strength = 0.0
        if voiced.sum() >= 3:
            times = self.times[indices]
            cents = 1200 * np.log2(pitch[voiced] / 440)
            lo, hi = np.percentile(cents, [5, 95])
            span, cent_std = float(hi - lo), float(np.std(cents))
            slope = float(np.polyfit(times[voiced], cents, 1)[0])
            adjacent = np.diff(times[voiced]) < 0.015
            if adjacent.any():
                steps = float(np.mean(np.abs(np.diff(cents)[adjacent]) >= 55))
            if voiced_fraction >= 0.65:
                continuous = np.interp(times, times[voiced], cents)
                fm_hz, fm_strength = _modulation(continuous, 100, 3, 15)

        breath_ratio = 0.0
        if len(samples) >= 2:
            hz, energy = welch(samples, fs=self.sample_rate, nperseg=min(len(samples), 2048))
            total = energy.sum()
            if total:
                breath_ratio = float(energy[hz > 4000].sum() / total)
        return AcousticFeatures(
            rms, depth, am_hz, am_strength, span, cent_std, slope, steps,
            fm_hz, fm_strength, voiced_fraction, breath_ratio,
        )

    def reference_features(self):
        """Summarize sustained regions independently so silences cannot set the AM depth."""
        if not len(self.envelope):
            return self.features()
        smoothed = uniform_filter1d(self.envelope, size=10)
        active = smoothed > 0.22 * np.percentile(smoothed, 95)
        edges = np.flatnonzero(np.diff(np.pad(active.astype(int), (1, 1))))
        features = [
            self.features(start / _ENVELOPE_RATE, end / _ENVELOPE_RATE)
            for start, end in zip(edges[::2], edges[1::2])
            if (end - start) / _ENVELOPE_RATE >= 0.30
        ]
        if not features:
            return self.features()
        return AcousticFeatures(**{
            field.name: float(np.median([getattr(feature, field.name) for feature in features]))
            for field in fields(AcousticFeatures)
        })


def _label(features):
    """Apply broad thresholds for modulation and pitch motion without track-specific rules."""
    f = features
    if f.rms < 0.003 or f.voiced_fraction < 0.25:
        return None
    fast_am = f.am_peak_hz >= 22 and f.am_concentration >= 0.24 and f.am_depth >= 0.14
    noisy_am = f.am_peak_hz >= 18 and f.am_concentration >= 0.15 and f.breath_energy_ratio >= 0.25
    if fast_am or noisy_am:
        return "花舌"
    regular_fm = 4 <= f.fm_peak_hz <= 14 and f.fm_concentration >= 0.48
    regular_am = 3 <= f.am_peak_hz <= 14 and f.am_concentration >= 0.49 and f.am_depth >= 0.27
    if regular_fm and 100 <= f.f0_cent_span <= 340 and f.f0_step_fraction >= 0.02:
        return "指颤音"
    if f.f0_cent_span >= 340:
        return "快速历音"
    if f.f0_cent_span >= 75 and abs(f.f0_cent_slope) >= 100 and f.f0_step_fraction < 0.05:
        return "连续滑音"
    if regular_fm and 10 <= f.f0_cent_span <= 130:
        return "复合震音" if regular_am else "音高震音"
    if regular_am and f.f0_cent_span < 160:
        return "气震音"
    return None


def _rank(values, step):
    buckets = [round(value / step) for value in values]
    return [1 + sum(other > bucket for other in buckets) for bucket in buckets]


def _reference_assessments(input_dir):
    features = [DiziAnalyzer.from_wav(input_dir / f"{track}.wav").reference_features()
                for track in REF_IDS]
    verdicts = []
    rates = []
    for f in features:
        label = _label(f)
        if label not in REF_VERDICTS:
            label = "连续滑音" if f.f0_cent_span >= 70 else "音高震音"
        verdicts.append(label)
        rates.append({
            "花舌": f.am_peak_hz, "指颤音": f.fm_peak_hz, "音高震音": f.fm_peak_hz,
            "复合震音": f.fm_peak_hz,
        }.get(label, 0.0))
    modulation = _rank(rates, step=1.5)
    excursions = _rank([f.f0_cent_span for f in features], step=35)
    assessments = [
        {
            "ref_id": track, "verdict": verdict,
            "disposition": {"音高震音": "核验入库", "复合震音": "拆分复合标注"}
            .get(verdict, "重分大类入库"),
            "modulation_rate_rank": mod_rank, "pitch_excursion_rank": pitch_rank,
            "evidence": f.evidence(),
        }
        for track, verdict, mod_rank, pitch_rank, f in zip(
            REF_IDS, verdicts, modulation, excursions, features
        )
    ]
    # Prefer periodic FM with a small pitch excursion and a shallow envelope.
    def purity(index):
        f = features[index]
        return (verdicts[index] == "音高震音",
                f.fm_concentration * min(1.0, f.f0_cent_span / 25)
                * (1 - f.am_depth) / (1 + f.f0_cent_span / 120))

    selected = max(range(len(REF_IDS)), key=purity)
    benchmark = features[selected]
    similar_fm = [
        (row, feature) for index, (row, feature) in enumerate(zip(assessments, features))
        if index != selected and row["verdict"] in {"音高震音", "复合震音"}
        and abs(feature.fm_peak_hz - benchmark.fm_peak_hz) <= 2
        and feature.am_depth > benchmark.am_depth
    ]
    comparison = max(similar_fm, key=lambda pair: pair[1].am_depth, default=None)
    disposition = comparison[0]["disposition"] if comparison else "重分大类入库"
    return REF_IDS[selected], assessments, disposition


def _locate_events(analyzer, *, window_sec, hop_sec):
    """Classify overlapping analysis windows and assign each one its central hop."""
    count = max(1, floor((analyzer.duration - window_sec) / hop_sec + 1e-9) + 1)
    margin = (window_sec - hop_sec) / 2
    events = []
    observed_compound = False
    for index in range(count):
        window_start = round(index * hop_sec, 9)
        window_end = min(round(window_start + window_sec, 9), analyzer.duration)
        start = round(index * hop_sec + margin, 9) if index else 0.0
        end = round((index + 1) * hop_sec + margin, 9) if index + 1 < count else analyzer.duration
        feature = analyzer.features(window_start, window_end)
        label = _label(feature)
        if label is None:
            continue
        if label == "复合震音":
            # The single-label scan retains the pitch label and records both measured modulations for Part C.
            observed_compound = True
            label = "音高震音"
        if (events and events[-1]["event_type"] == label and events[-1]["end_sec"] == start
                and end - events[-1]["start_sec"] <= 10.0):
            events[-1]["end_sec"] = end
        else:
            events.append({"track_id": EVENT_TRACK, "start_sec": start, "end_sec": end,
                           "event_type": label, "evidence": feature.evidence()})
    for event in events:
        start, end = event["start_sec"], event["end_sec"]
        if end - start >= 0.70 - 1e-9 and event["event_type"] in {"音高震音", "花舌"}:
            samples = analyzer.samples[round(start * analyzer.sample_rate):round(end * analyzer.sample_rate)]
            try:
                event["pitch_note"] = measure_pitch_note(samples, analyzer.sample_rate)["pitch_note"]
            except ValueError:
                pass
    return events, observed_compound


def run_dizi_dsp_baseline(task_dir, *, window_sec=0.80, hop_sec=0.40):
    """Produce a diagnosis from the eight public WAVs and the public window times."""
    if not isfinite(window_sec) or not 0 < hop_sec <= window_sec:
        raise ValueError("Expected finite durations with 0 < hop_sec <= window_sec")
    input_dir = Path(task_dir) / "input"
    selected, assessments, comparison_disposition = _reference_assessments(input_dir)
    event_audio = DiziAnalyzer.from_wav(input_dir / f"{EVENT_TRACK}.wav")
    events, observed_compound = _locate_events(event_audio, window_sec=window_sec, hop_sec=hop_sec)
    window_audio = DiziAnalyzer.from_wav(input_dir / f"{WINDOW_TRACK}.wav")
    windows = []
    public_windows = json.loads((input_dir / "technique_windows.json").read_text(encoding="utf-8"))
    for window in public_windows:
        feature = window_audio.features(window["start_sec"], window["end_sec"])
        label = _label(feature)
        if label == "复合震音":
            label = "音高震音"
        windows.append({"track_id": window["track_id"], "window_id": window["window_id"],
                        "technique": label or "平吹无技法",
                        "dsp_trap_note": feature.evidence()})

    q2_alarm = any(_label(event_audio.features(start, end)) for start, end in Q2_EVENT_SPANS) or any(
        row["window_id"] == Q2_WINDOW_ID and row["technique"] != "平吹无技法" for row in windows
    )
    ref_verdicts = {row["verdict"] for row in assessments}
    return {
        "part_a": {"selected_ref": selected, "ref_assessments": assessments},
        "part_b": {"events": events, "technique_windows": windows},
        "part_c_decisions": {
            "q1_verdict": comparison_disposition,
            "q2_verdict": "标为演奏技法" if q2_alarm else "确认无技法",
            "q3_verdict": "重分大类入库" if {"花舌", "指颤音"} <= ref_verdicts else "核验入库",
            "q4_verdict": "听感纠偏DSP" if observed_compound else "以DSP为准",
            "q5_verdict": "双轨并标保留" if observed_compound else "强行单选删除",
        },
    }
