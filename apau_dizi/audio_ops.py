"""Prepare and validate the task's WAV files."""

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .schemas import EVENT_TRACK, REF_IDS, WINDOW_TRACK

SAMPLE_RATE = 48000
SUBTYPE = "PCM_24"
FADE_SECONDS = 0.015
REFERENCE_RMS_DBFS = -20.0
PEAK_DBFS = -1.5
TASK_PEAK_LIMIT_DBFS = -1.0
MAX_TOTAL_SECONDS = 180.0
AUDIO_NAMES = frozenset(f"{track}.wav" for track in (*REF_IDS, EVENT_TRACK, WINDOW_TRACK))


def dbfs(value):
    return 20.0 * math.log10(value) if value > 0 else None


def resample(samples, source_rate, target_rate):
    if target_rate == source_rate:
        return samples.copy()
    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(samples, target_rate // divisor, source_rate // divisor)


def slice_mono(path, start_sec, end_sec):
    """Read the specified source frames and return an exact-length 48 kHz slice."""
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        start, end = round(start_sec * rate), round(end_sec * rate)
        if not 0 <= start < end <= source.frames:
            raise ValueError(f"Slice [{start_sec}, {end_sec}] is outside {path}")
        source.seek(start)
        frames = source.read(end - start, dtype="float64", always_2d=True)
    if frames.shape[0] != end - start or not np.isfinite(frames).all():
        raise ValueError(f"Incomplete or non-finite source audio in {path}")
    samples = resample(frames.mean(axis=1), rate, SAMPLE_RATE)
    length = round(end_sec * SAMPLE_RATE) - round(start_sec * SAMPLE_RATE)
    if len(samples) < length:
        samples = np.pad(samples, (0, length - len(samples)), mode="edge")
    return samples[:length]


def apply_fades(samples):
    samples = samples.copy()
    edge = min(round(FADE_SECONDS * SAMPLE_RATE), len(samples) // 2)
    if edge:
        fade = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, edge))
        samples[:edge] *= fade
        samples[-edge:] *= fade[::-1]
    return samples


def normalize(samples, *, reference):
    """Use one gain for the entire slice, with peak headroom for references."""
    peak = float(np.max(np.abs(samples)))
    if not math.isfinite(peak) or peak == 0:
        raise ValueError("Cannot normalize silent or non-finite audio")
    ceiling = 10 ** (PEAK_DBFS / 20)
    if reference:
        # One PCM step of headroom keeps the encoded peak strictly under the ceiling.
        peak_gain = (ceiling - 2 ** -23) / peak
        rms = float(np.sqrt(np.mean(np.square(samples))))
        return samples * min(10 ** (REFERENCE_RMS_DBFS / 20) / rms, peak_gain)
    return samples * (ceiling / peak)


def export_clip(source_path, output_path, start_sec, end_sec, *, reference):
    samples = normalize(
        apply_fades(slice_mono(source_path, start_sec, end_sec)), reference=reference
    )
    sf.write(output_path, samples, SAMPLE_RATE, format="WAV", subtype=SUBTYPE)
    return samples


def check_task_audio(task_dir):
    """Inspect the encoded files and return per-track measurements and failures."""
    input_dir = Path(task_dir) / "input"
    files = sorted(path for path in input_dir.iterdir() if path.suffix.lower() == ".wav") \
        if input_dir.is_dir() else []
    missing = sorted(AUDIO_NAMES - {path.name for path in files})
    errors = [f"Missing audio file {name}" for name in missing]
    tracks = {}
    total_duration = 0.0
    peak_limit = 10 ** (TASK_PEAK_LIMIT_DBFS / 20)
    for path in files:
        if path.name not in AUDIO_NAMES:
            errors.append(f"Non-neutral or unexpected audio filename {path.name}")
        try:
            info = sf.info(path)
            samples, _ = sf.read(path, dtype="float64")
        except (OSError, RuntimeError) as exc:
            errors.append(f"Unable to read {path.name} ({exc})")
            continue
        total_duration += info.duration
        if (info.format, info.samplerate, info.channels, info.subtype) != (
            "WAV", SAMPLE_RATE, 1, SUBTYPE
        ):
            errors.append(f"{path.name} must be 48000 Hz mono PCM_24 WAV")
        track = {
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "subtype": info.subtype,
            "frames": info.frames,
            "duration_sec": info.duration,
            "peak_dbfs": None,
            "rms_dbfs": None,
        }
        tracks[path.name] = track
        if not samples.size or not np.isfinite(samples).all():
            errors.append(f"{path.name} is empty or contains NaN/Inf")
            continue
        peak = float(np.max(np.abs(samples)))
        track["peak_dbfs"] = dbfs(peak)
        track["rms_dbfs"] = dbfs(float(np.sqrt(np.mean(np.square(samples)))))
        if peak >= peak_limit:
            errors.append(f"{path.name} peak must be below -1.0 dBFS")
    if total_duration > MAX_TOTAL_SECONDS:
        errors.append(f"Total duration {total_duration:.3f} s exceeds 180.0 s")
    return {
        "ok": not errors,
        "total_duration_sec": round(total_duration, 9),
        "tracks": tracks,
        "errors": errors,
    }
