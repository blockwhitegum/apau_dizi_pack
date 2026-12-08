"""Sample-accurate operations and encoded WAV checks for the U2-Dizi bundle."""

import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, welch
from scipy.stats import rankdata

from .schemas import EVENT_TRACK, MIX_IDS, WINDOW_TRACK

SAMPLE_RATE = 48000
SUBTYPE = "PCM_24"
MIX_SECONDS = 3.80
MIX_RMS_DBFS = -18.0
PEAK_DBFS = -1.50
PCM_STEP = 2 ** -23
MAX_TOTAL_SECONDS = 180.0
TRACK_SECONDS = dict.fromkeys(MIX_IDS, MIX_SECONDS) | {EVENT_TRACK: 40.0, WINDOW_TRACK: 32.0}
AUDIO_NAMES = frozenset(f"{track}.wav" for track in TRACK_SECONDS)
INPUT_NAMES = AUDIO_NAMES | {"prompt.md", "technique_windows.json", "answer_contract.json"}


def frames(seconds):
    return round(seconds * SAMPLE_RATE)


def section_samples(samples, start, end):
    return samples[frames(start):frames(end)]


def rms(samples):
    return float(np.sqrt(np.mean(np.square(samples))))


def dbfs(value):
    return 20.0 * math.log10(value) if value > 0 else None


def gain(db):
    return 10 ** (db / 20)


def level(samples, target_rms):
    measured = rms(samples)
    if not math.isfinite(measured) or measured <= 0:
        raise ValueError("Cannot set the RMS of silent or non-finite audio")
    return samples * (target_rms / measured)


def resample(samples, source_rate, target_rate):
    if target_rate == source_rate:
        return samples.copy()
    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(samples, target_rate // divisor, source_rate // divisor)


def pitch_shift_semitones(samples, semitones):
    """Transpose by resampling once, keeping the resulting change in duration."""
    if type(semitones) is not int:
        raise ValueError("Pitch shifts must be in integer semitones")
    if not semitones:
        return samples.copy()
    ratio = Fraction(2 ** (-semitones / 12)).limit_denominator(4096)
    return resample_poly(samples, ratio.numerator, ratio.denominator)


def read_mono(path, start_frame, end_frame):
    """Read a half-open source interval at its original rate and convert to 48 kHz."""
    with sf.SoundFile(path) as source:
        if not 0 <= start_frame < end_frame <= source.frames:
            raise ValueError(f"Invalid original frame interval for {Path(path).name}")
        source.seek(start_frame)
        data = source.read(end_frame - start_frame, dtype="float64", always_2d=True)
        rate = source.samplerate
    if len(data) != end_frame - start_frame or not np.isfinite(data).all():
        raise ValueError(f"Incomplete or non-finite source audio in {Path(path).name}")
    return resample(data.mean(axis=1), rate, SAMPLE_RATE)


def apply_fades(samples, seconds=0.015):
    samples = samples.copy()
    edge = min(frames(seconds), len(samples) // 2)
    if edge:
        fade = np.sin(np.linspace(0, np.pi / 2, edge)) ** 2
        samples[:edge] *= fade
        samples[-edge:] *= fade[::-1]
    return samples


def crossfade(parts, seconds):
    """Join real excerpts using equal-power fades of the specified duration."""
    overlap = frames(seconds)
    if overlap < 2 or any(len(part) < 2 * overlap for part in parts):
        raise ValueError("Each crossfaded excerpt needs room for the requested overlap")
    angle = np.linspace(0, np.pi / 2, overlap)
    fade_in, fade_out = np.sin(angle), np.cos(angle)
    result = parts[0]
    for following in parts[1:]:
        middle = result[-overlap:] * fade_out + following[:overlap] * fade_in
        result = np.concatenate((result[:-overlap], middle, following[overlap:]))
    return result


def normalize_peak(samples):
    peak = float(np.max(np.abs(samples)))
    if not math.isfinite(peak) or not peak:
        raise ValueError("Cannot set the peak of silent or non-finite audio")
    return samples * ((gain(PEAK_DBFS) - PCM_STEP) / peak)


def write_wav(path, samples):
    sf.write(path, samples, SAMPLE_RATE, format="WAV", subtype=SUBTYPE)


def masking_features(samples):
    """Five scalar summaries from the encoded mono signal."""
    hz, power = welch(samples, fs=SAMPLE_RATE, nperseg=4096)
    total = power.sum()
    center = np.dot(hz, power) / total
    return {
        "below_400_hz": float(power[hz < 400].sum() / total),
        "tilt_above_2500_below_1000": float(power[hz > 2500].sum() / power[hz < 1000].sum()),
        "spectral_flatness": float(np.exp(np.mean(np.log(np.maximum(power, 1e-30)))) / power.mean()),
        "spectral_bandwidth": float(np.sqrt(np.dot((hz - center) ** 2, power) / total)),
        "crest_factor": float(np.max(np.abs(samples)) / rms(samples)),
    }


def masking_aucs(input_dir, masked):
    features = [masking_features(sf.read(Path(input_dir) / f"{track}.wav")[0]) for track in MIX_IDS]
    count = sum(masked)
    return {
        name: float((rankdata([row[name] for row in features])[masked].sum() - count * (count + 1) / 2)
                    / (count * (len(features) - count)))
        for name in features[0]
    }


def check_task_audio(task_dir):
    """Verify the actual PCM format, sample counts and levels."""
    input_dir = Path(task_dir) / "input"
    files = sorted(path for path in input_dir.iterdir() if path.suffix.lower() == ".wav") \
        if input_dir.is_dir() else []
    errors = [f"Missing audio file {name}" for name in sorted(AUDIO_NAMES - {p.name for p in files})]
    tracks = {}
    for path in files:
        if path.name not in AUDIO_NAMES:
            errors.append(f"Unexpected audio filename {path.name}")
        try:
            info = sf.info(path)
            samples, _ = sf.read(path, dtype="float64")
        except (OSError, RuntimeError):
            errors.append(f"Unable to read {path.name}")
            continue
        if (info.format, info.samplerate, info.channels, info.subtype) != ("WAV", SAMPLE_RATE, 1, SUBTYPE):
            errors.append(f"{path.name} must be 48000 Hz mono PCM_24 WAV")
        track_seconds = TRACK_SECONDS.get(path.stem)
        if track_seconds is not None and info.frames != frames(track_seconds):
            errors.append(f"{path.name} must contain exactly {frames(track_seconds)} frames")
        if not samples.size or not np.isfinite(samples).all() or not np.any(samples):
            errors.append(f"{path.name} is silent, empty or non-finite")
            continue
        peak, mean = float(np.max(np.abs(samples))), rms(samples)
        tracks[path.name] = {
            "sample_rate": info.samplerate, "channels": info.channels, "subtype": info.subtype,
            "frames": info.frames, "duration_sec": info.duration, "peak_dbfs": dbfs(peak), "rms_dbfs": dbfs(mean),
        }
        if peak >= gain(PEAK_DBFS):
            errors.append(f"{path.name} peak must be below the -1.50 dBFS build ceiling")
        if path.stem in MIX_IDS and abs(dbfs(mean) - MIX_RMS_DBFS) > 0.00001:
            errors.append(f"{path.name} RMS must be -18.00 dBFS")
        if path.stem in {EVENT_TRACK, WINDOW_TRACK} and abs(peak - gain(PEAK_DBFS)) > 3 * PCM_STEP:
            errors.append(f"{path.name} peak must round to the -1.50 dBFS build ceiling")
    duration = math.fsum(track["duration_sec"] for track in tracks.values())
    if duration > MAX_TOTAL_SECONDS or abs(duration - 94.80) > 1e-9:
        errors.append(f"Expected 94.80 seconds of audio, got {duration:.3f}")
    return {"ok": not errors, "total_duration_sec": duration, "tracks": tracks, "errors": errors}
