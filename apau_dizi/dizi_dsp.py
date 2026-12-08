"""Public-audio baselines using single-pitch tracking and carrier analysis."""

from dataclasses import dataclass, fields
from math import floor, isfinite, log2
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import stft, welch
from scipy.stats import rankdata

from .audio_ops import SAMPLE_RATE, masking_features, resample
from .schemas import EVENT_TRACK, MIX_IDS, VERDICT_DISPOSITION, WINDOW_TRACK, read_json_array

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
        "pitch_note": _midi_note(nearest),
        "f0_hz": fundamental,
        "gt_midi": midi,
        "offset_cents": round((midi - nearest) * 100, 2),
        "voiced_frames": len(voiced),
        "analysis_frames": len(pitch),
    }


def _midi_note(midi):
    return f"{_NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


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

    def pitch_note(self, start, end):
        span = self.samples[round(start * self.sample_rate):round(end * self.sample_rate)]
        return measure_pitch_note(span, self.sample_rate)["pitch_note"]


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


@dataclass(frozen=True)
class CarrierFeatures:
    acoustic: AcousticFeatures
    backing_am: float
    backing_glide: bool
    harmonic_density: float
    carrier_fraction: float
    percussive_fraction: float

    def evidence(self):
        return (self.acoustic.evidence() + f"载波谐波密度 {self.harmonic_density:.2f}，"
                f"主梳状谱能量比 {self.carrier_fraction:.2f}，"
                f"非载波调制峰 {self.backing_am:.1f} Hz。")


_CARRIER_RATE = 24000
_CARRIER_HZ = 100
_SUB_BANDS = (500, 750, 1100, 1600, 2400, 3500, 5200, 8000)


def _continuous_path(scores):
    """Track a harmonic-comb candidate with inexpensive local motion and note resets."""
    bins, frames_count = scores.shape
    previous = scores[:, 0]
    parents = np.empty(scores.shape, dtype=np.int16)
    ids = np.arange(bins)
    neighbors = np.clip(ids + np.arange(-3, 4)[:, None], 0, bins - 1)
    costs = 0.14 * np.abs(np.arange(-3, 4))[:, None]
    for index in range(1, frames_count):
        local = previous[neighbors] - costs
        offset = np.argmax(local, axis=0)
        scores_local = local[offset, ids]
        jump = np.argmax(previous)
        use_jump = previous[jump] - 0.8 > scores_local
        parents[:, index] = np.where(use_jump, jump, neighbors[offset, ids])
        previous = scores[:, index] + np.where(use_jump, previous[jump] - 0.8, scores_local)
    path = np.empty(frames_count, dtype=int)
    path[-1] = np.argmax(previous)
    for index in range(frames_count - 1, 0, -1):
        path[index - 1] = parents[path[index], index]
    return path


def _carrier_tracks(hz, magnitude):
    """Use HPSS and a >900 Hz comb to estimate dominant and competing tracks."""
    horizontal = median_filter(magnitude, size=(1, 21))
    vertical = median_filter(magnitude, size=(15, 1))
    power = magnitude ** 2
    harmonic_power = power * horizontal ** 2 / np.maximum(horizontal ** 2 + vertical ** 2, 1e-20)
    bin_hz = hz[1]
    midi = np.arange(57, 100, 1 / 6)
    fundamentals = 440 * np.exp2((midi - 69) / 12)
    partials = fundamentals[:, None] * np.arange(1, 13)
    valid = (partials >= 900) & (partials < _SUB_BANDS[-1])
    bins = np.minimum(np.rint(partials / bin_hz).astype(int), len(hz) - 2)
    peaks = np.maximum.reduce([harmonic_power[np.maximum(0, bins + off)] for off in (-1, 0, 1)])
    neighborhood = uniform_filter1d(harmonic_power, size=11, axis=0)[bins]
    local_peaks = np.maximum(0, peaks - neighborhood)
    # Suppress subharmonic combs with many unfilled tooth positions.
    energy = np.maximum(np.max(harmonic_power, axis=0), 1e-12)
    support = np.sqrt(local_peaks / energy)
    weight = valid / np.sqrt(np.arange(1, 13))[None, :]
    comb = np.sum(support * weight[..., None], axis=1) / np.sqrt(weight.sum(axis=1, keepdims=True))
    path = _continuous_path(comb)
    columns = np.arange(len(path))
    # The fundamental may sit below the high-pass region. Include its bin
    # when projecting the tracked carrier back onto the full spectrogram.
    distances = np.abs(hz[:, None] / fundamentals[path] - np.rint(hz[:, None] / fundamentals[path]))
    bound = 1.6 * bin_hz / fundamentals[path] + 0.012 * hz[:, None] / fundamentals[path]
    carrier_mask = (distances <= bound) & (hz[:, None] >= 0.85 * fundamentals[path])
    carrier = harmonic_power * carrier_mask
    rest = np.maximum(power - carrier, 0.0)
    density = ((support[path, :, columns] > 0.12) * valid[path]).sum(axis=1) / valid[path].sum(axis=1)
    residual_score = np.where(np.abs(midi[:, None] - midi[path]) >= 1, comb, -1)
    competitor = _continuous_path(residual_score)
    return (
        midi[path], midi[competitor], comb[path, columns], density, carrier, rest,
        (power - harmonic_power).sum(axis=0) / np.maximum(power.sum(axis=0), 1e-20),
    )


def _band_envelopes(hz, spectral_power):
    return np.array([np.sqrt(spectral_power[(hz >= low) & (hz < high)].sum(axis=0))
                     for low, high in zip(_SUB_BANDS, _SUB_BANDS[1:])])


def _sub_band_modulation(bands, lower, upper):
    """Rank detrended modulation FFT peaks across 0.5–8 kHz carrier bands."""
    if bands.shape[1] < 28:
        return 0.0, 0.0, 0.0
    frequency, energy = welch(bands, fs=_CARRIER_HZ, nperseg=min(bands.shape[1], 128),
                              detrend="linear", axis=1)
    chosen = (frequency >= lower) & (frequency <= upper)
    power = energy[:, chosen]
    shares = power / np.maximum(energy.sum(axis=1, keepdims=True), 1e-20)
    weight = np.sqrt(np.mean(bands ** 2, axis=1))
    weight /= max(weight.sum(), 1e-20)
    pooled = np.sum(shares * weight[:, None], axis=0)
    peak = int(np.argmax(pooled))
    pulse = float(pooled[max(0, peak - 1):peak + 2].sum())
    concentration = pulse / max(float(pooled.sum()), 1e-20)
    quiet, loud = np.percentile(np.sum(bands, axis=0), [10, 90])
    depth = float((loud - quiet) / max(loud + quiet, 1e-20))
    return float(frequency[chosen][peak]), concentration, depth


class CarrierAnalyzer(DiziAnalyzer):
    """Track competing harmonic carriers and test attribution with timbre proxies."""

    def __init__(self, samples, sample_rate):
        self.samples = samples
        self.sample_rate = sample_rate
        self.duration = len(samples) / sample_rate
        samples = resample(samples, sample_rate, _CARRIER_RATE)
        hop = _CARRIER_RATE // _CARRIER_HZ
        hz, self.times, spectrum = stft(samples, fs=_CARRIER_RATE, nperseg=4 * hop,
                                       noverlap=3 * hop, nfft=2048)
        midi, self.competitor, self.salience, self.density, carrier, rest, self.percussive = (
            _carrier_tracks(hz, np.abs(spectrum).astype(np.float32))
        )
        self.carrier_bands = _band_envelopes(hz, carrier)
        self.backing_bands = _band_envelopes(hz, rest)
        carrier_power = carrier.sum(axis=0)
        self.carrier_fraction = carrier_power / np.maximum(carrier_power + rest.sum(axis=0), 1e-20)
        self.air = rest[hz > 4000].sum(axis=0) / np.maximum(rest.sum(axis=0) + carrier_power, 1e-20)
        # Framewise evidence favors a bright sparse carrier with room for the
        # flute's breath noise. Dense sustained spectra lower that confidence.
        quality = self.salience * (0.6 + self.carrier_fraction)
        self.midi = np.where(quality >= max(0.10, 0.23 * np.percentile(quality, 90)), midi, np.nan)

    def features(self, start=0.0, end=None):
        end = self.duration if end is None else end
        window = (self.times >= start) & (self.times < end)
        midi = self.midi[window]
        voiced = np.isfinite(midi)
        am, concentration, depth = _sub_band_modulation(self.carrier_bands[:, window], 3, 45)
        support_am, support_strength, support_depth = _sub_band_modulation(
            self.backing_bands[:, window], 8, 45
        )
        span = dev = slope = steps = fm = fm_strength = 0.0
        if voiced.sum() >= 3:
            time = self.times[window]
            cents = midi[voiced] * 100.0
            lo, hi = np.percentile(cents, [5, 95])
            span, dev = float(hi - lo), float(np.std(cents))
            slope = float(np.polyfit(time[voiced], cents, 1)[0])
            steps = float(np.mean(np.abs(np.diff(cents)) >= 55))
            fm, fm_strength = _modulation(np.interp(time, time[voiced], cents), _CARRIER_HZ, 3, 15)
        sample_slice = self.samples[round(start * self.sample_rate):round(end * self.sample_rate)]
        residual = self.competitor[window]
        moves = np.diff(median_filter(residual, size=5)) if len(residual) >= 5 else np.empty(0)
        # Score gradual motion spread over adjacent frames, with direction consistency.
        glide_motion = uniform_filter1d(np.clip(moves, -0.32, 0.32), 19) if len(moves) else moves
        backing_glide = bool(len(glide_motion) and np.max(np.abs(glide_motion)) * 19 >= 2)
        return CarrierFeatures(
            AcousticFeatures(float(np.sqrt(np.mean(sample_slice ** 2))), depth, am, concentration,
                             span, dev, slope, steps, fm, fm_strength, float(np.mean(voiced)),
                             float(np.mean(self.air[window]))),
            support_am if support_strength >= 0.30 and support_depth >= 0.17 else 0.0,
            backing_glide, float(np.mean(self.density[window])), float(np.mean(self.carrier_fraction[window])),
            float(np.mean(self.percussive[window])),
        )

    def pitch_note(self, start, end):
        midi = self.midi[(self.times >= start) & (self.times < end)]
        steady = midi[np.isfinite(midi)]
        if len(steady) < 3:
            raise ValueError("Too few carrier frames to infer an octave")
        return _midi_note(round(float(np.median(steady))))


def _purity(f):
    return (f.fm_concentration * min(1, f.f0_cent_span / 25)
            * (1 - min(f.am_depth, 1)) / (1 + f.f0_cent_span / 120))


def _mix_assessments(input_dir, analyzer_class):
    analyzers = [analyzer_class.from_wav(input_dir / f"{track}.wav") for track in MIX_IDS]
    carrier = analyzer_class is CarrierAnalyzer
    proxy = [analyzer.features() if carrier else analyzer.reference_features() for analyzer in analyzers]
    acoustics = [p.acoustic for p in proxy] if carrier else proxy
    labels = [_label(f) for f in acoustics]
    if carrier:
        summary = [masking_features(a.samples) for a in analyzers]
        ranks = {key: rankdata([row[key] for row in summary]) / len(summary) for key in summary[0]}
        # Low-end strength and dense partials argue for covering accompaniment.
        # Weight segmentation and source-model confidence above any single proxy.
        bias = (ranks["below_400_hz"] + ranks["spectral_flatness"] + ranks["crest_factor"]
                + 1 - ranks["tilt_above_2500_below_1000"] + 1 - ranks["spectral_bandwidth"]) / 5
        prominence = [p.carrier_fraction - 0.19 * p.harmonic_density
                      - 0.12 * p.percussive_fraction - 0.20 * vote for p, vote in zip(proxy, bias)]
        masked = [confidence < 0.25 for confidence in prominence]
        confounds = [p.backing_am >= 8 or p.backing_glide for p in proxy]
    else:
        prominence = [f.voiced_fraction - 0.25 * f.am_depth for f in acoustics]
        masked = [confidence < 0.53 for confidence in prominence]
        confounds = [f.am_peak_hz >= 8 and f.am_concentration >= 0.38 and f.am_depth >= 0.22 for f in acoustics]
    selected = max(range(len(MIX_IDS)), key=lambda i: (
        not masked[i] and labels[i] == "音高震音",
        _purity(acoustics[i]) + 0.10 * prominence[i],
    ))
    faults = {
        "花舌": "主奏花舌混入", "指颤音": "主奏指颤混入",
        "复合震音": "主奏复合气震", "气震音": "主奏复合气震",
    }
    rows = []
    for i, track in enumerate(MIX_IDS):
        verdict = "合格纯震主奏混音" if i == selected else (
            "伴奏掩蔽主奏" if masked[i] else faults.get(labels[i], "主奏滑历音无震音")
        )
        rows.append({"mix_id": track, "verdict": verdict, "disposition": VERDICT_DISPOSITION[verdict],
                     "lead_prominence": "伴奏掩蔽" if masked[i] else "主奏清晰",
                     "backing_confounder": bool(confounds[i]), "evidence": proxy[i].evidence()})
    return MIX_IDS[selected], rows


def _locate_events(analyzer, *, window_sec, hop_sec, classify):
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
        label = classify(feature)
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
            try:
                event["pitch_note"] = analyzer.pitch_note(start, end)
            except ValueError:
                pass
    return events, observed_compound


def _carrier_label(feature):
    f = feature.acoustic
    attribution = feature.carrier_fraction - 0.24 * feature.harmonic_density
    return _label(f) if attribution >= 0.14 else None


def _window_label(feature, classify):
    label = classify(feature)
    if isinstance(feature, CarrierFeatures):
        # Competing membrane/reed/bow signatures are inferred from the comb's
        # density and residual modulation, with window order ignored.
        clear_solo = feature.carrier_fraction - 0.18 * feature.harmonic_density >= 0.32
        if not clear_solo and feature.backing_am >= 18:
            return "伴奏花舌_主奏平吹"
        if not clear_solo and feature.backing_glide:
            return "伴奏滑音_主奏平吹"
        if feature.carrier_fraction < 0.20:
            return "伴奏掩蔽主奏"
    return {
        "花舌": "主奏花舌_伴奏平稳", "连续滑音": "主奏滑音_伴奏平稳",
        "快速历音": "主奏滑音_伴奏平稳", "气震音": "主奏气震_伴奏平稳",
        "复合震音": "主奏气震_伴奏平稳",
    }.get(label, "双声部均平稳")


def _run_signal_baseline(task_dir, analyzer_class, classify, *, window_sec, hop_sec):
    if not isfinite(window_sec) or not 0 < hop_sec <= window_sec:
        raise ValueError("Expected finite durations with 0 < hop_sec <= window_sec")
    input_dir = Path(task_dir) / "input"
    selected, assessments = _mix_assessments(input_dir, analyzer_class)
    event_audio = analyzer_class.from_wav(input_dir / f"{EVENT_TRACK}.wav")
    events, observed_compound = _locate_events(event_audio, window_sec=window_sec, hop_sec=hop_sec, classify=classify)
    window_audio = analyzer_class.from_wav(input_dir / f"{WINDOW_TRACK}.wav")
    windows = []
    public_windows = read_json_array(input_dir / "technique_windows.json")
    for window in public_windows:
        feature = window_audio.features(window["start_sec"], window["end_sec"])
        windows.append({"track_id": window["track_id"], "window_id": window["window_id"],
                        "technique": _window_label(feature, classify),
                        "dsp_trap_note": feature.evidence()})

    detected_backing = any(row["technique"].endswith("_主奏平吹") for row in windows)
    masked = any(row["verdict"] == "伴奏掩蔽主奏" for row in assessments)
    return {
        "part_a": {"selected_mix": selected, "mix_assessments": assessments},
        "part_b": {"events": events, "technique_windows": windows},
        "part_c_decisions": {
            "q1_verdict": "核验放行",
            "q2_verdict": "确认伴奏干扰_主奏无技法" if detected_backing else "标为主奏技法",
            "q3_verdict": "调整混音比例重混" if masked else "退回重选主奏轨",
            "q4_verdict": "听感流分离纠偏DSP" if detected_backing or observed_compound else "以单音DSP为准",
            "q5_verdict": "双轨并标保留" if observed_compound else "强行单选删除",
        },
    }


def run_dizi_dsp_baseline(task_dir, *, window_sec=0.80, hop_sec=0.40):
    """Analyze the public mixture as a single AM/FM trajectory."""
    return _run_signal_baseline(task_dir, DiziAnalyzer, _label, window_sec=window_sec, hop_sec=hop_sec)


def run_carrier_attack(task_dir):
    """Attack voice attribution with HPSS, multiband modulation and tracked harmonic combs."""
    return _run_signal_baseline(task_dir, CarrierAnalyzer, _carrier_label, window_sec=0.70, hop_sec=0.20)
