"""Three-Layer Real Non-Speech Acoustic Interference Bank (Ambient + Bursts + BGM).

Replaces synthetic pink noise fallback with split-isolated real acoustic corpora already present
on the server:
  - Layer 1 (Ambient Bed): `DNS5_noise_fullband_vad_filtered`, `DEMAND`, `WHAM`, OpenSLR28 isotropic noises.
  - Layer 2 (Non-Stationary Bursts): `AudioSet_balanced_nohuman` (keyboards, doors, clapping, dishes).
  - Layer 3 (Continuous Music/BGM): `MUSAN/music` (injected at configurable `bgm_prob` to close the
    loop with Stage-1 SWIPE BGM removal — mixture has real BGM while target GT has strictly zero BGM!).
"""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import scipy.signal as sig
import soundfile as sf

from avtse_curator.audio.dsp import apply_half_hann_fade

_AUDIO_EXTS = (".wav", ".flac", ".ogg")


def _split_for_path(rel_key: str) -> str:
    h = int(hashlib.sha256(rel_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "val"
    return "test"


def _scan_split_files(dirs: Sequence[str | Path], split: str, max_files: int = 8000) -> list[Path]:
    out: list[Path] = []
    for d in dirs:
        p = Path(d)
        # Auto-resolve nested OpenSLR MUSAN archive layout (`.../musan/music` -> `.../musan/musan/music`)
        if not p.is_dir() and p.parent.is_dir():
            alt = p.parent / p.parent.name / p.name
            if alt.is_dir():
                p = alt
        if not p.is_dir():
            warnings.warn(f"ThreeLayerNoiseBank: configured noise directory not found: {d}", RuntimeWarning, stacklevel=3)
            continue
        found_here = 0
        for fp in sorted(p.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in _AUDIO_EXTS:
                continue
            rel = str(fp.relative_to(p))
            if split == "all" or _split_for_path(f"{p.name}/{rel}") == split:
                out.append(fp)
                found_here += 1
                if len(out) >= max_files:
                    return out
        if found_here == 0:
            warnings.warn(
                f"ThreeLayerNoiseBank: 0 audio files found in {p} for split={split!r}",
                RuntimeWarning,
                stacklevel=3,
            )
    return out


def _read_random_segment(path: Path, n_samples: int, rng: np.random.Generator, target_sr: int = 16000) -> np.ndarray:
    try:
        with sf.SoundFile(str(path)) as f:
            sr_in = int(f.samplerate)
            total_f = int(f.frames)
            if total_f <= 0 or sr_in <= 0:
                return np.zeros(n_samples, dtype=np.float32)
            need_in = max(1, int(round(n_samples * (sr_in / float(target_sr)))))
            if total_f > need_in:
                st = int(rng.integers(0, total_f - need_in + 1))
                f.seek(st)
                raw = f.read(frames=need_in, dtype="float32", always_2d=True)
            else:
                raw = f.read(dtype="float32", always_2d=True)
    except Exception:
        return np.zeros(n_samples, dtype=np.float32)
    mono = raw.mean(axis=1, dtype=np.float32)
    if not np.all(np.isfinite(mono)):
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if sr_in != int(target_sr) and mono.size > 0:
        g = int(np.gcd(sr_in, int(target_sr)))
        mono = sig.resample_poly(mono, int(target_sr) // g, sr_in // g).astype(np.float32)
    if mono.size == 0:
        return np.zeros(n_samples, dtype=np.float32)
    if mono.size >= n_samples:
        return np.ascontiguousarray(mono[:n_samples], dtype=np.float32)
    reps = (n_samples + mono.size - 1) // mono.size
    return np.ascontiguousarray(np.tile(mono, reps)[:n_samples], dtype=np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if x.size > 0 else 0.0


class ThreeLayerNoiseBank:
    """Split-isolated 3-layer real noise + burst + BGM generator for LongFormAVTSEDataset."""

    def __init__(
        self,
        *,
        ambient_dirs: Sequence[str | Path] = (),
        burst_dirs: Sequence[str | Path] = (),
        music_dirs: Sequence[str | Path] = (),
        split: str = "train",
        sr: int = 16000,
        burst_prob: float = 0.50,
        bgm_prob: float = 0.22,
        max_files_per_layer: int = 6000,
    ) -> None:
        if split not in ("train", "val", "test", "all"):
            raise ValueError(f"split must be 'train', 'val', 'test', or 'all', got {split!r}")
        self.split = split
        self.sr = int(sr)
        self.burst_prob = float(burst_prob)
        self.bgm_prob = float(bgm_prob)
        self.ambient_files = _scan_split_files(ambient_dirs, split, max_files=max_files_per_layer)
        self.burst_files = _scan_split_files(burst_dirs, split, max_files=max_files_per_layer)
        self.music_files = _scan_split_files(music_dirs, split, max_files=max_files_per_layer)

    @property
    def has_any_real_audio(self) -> bool:
        return bool(self.ambient_files or self.burst_files or self.music_files)

    def sample_episode_noise(
        self,
        rng: np.random.Generator,
        n_samples: int,
        *,
        bgm_prob_override: float | None = None,
        burst_prob_override: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Synthesize a 3-layer unit-scaled real interference track plus diagnostic metadata."""
        meta = {"has_real_ambient": False, "num_bursts": 0, "has_bgm": False}
        out = np.zeros(n_samples, dtype=np.float32)
        eff_burst_prob = self.burst_prob if burst_prob_override is None else float(burst_prob_override)
        eff_bgm_prob = self.bgm_prob if bgm_prob_override is None else float(bgm_prob_override)

        # Layer 1: Stationary / quasi-stationary ambient background bed
        if self.ambient_files:
            fp = self.ambient_files[int(rng.integers(0, len(self.ambient_files)))]
            amb = _read_random_segment(fp, n_samples, rng, target_sr=self.sr)
            r = _rms(amb)
            if r > 1e-6:
                out += amb / r
                meta["has_real_ambient"] = True
        if not meta["has_real_ambient"]:
            white = rng.standard_normal(n_samples).astype(np.float32)
            freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(self.sr))
            shaped = np.fft.irfft(np.fft.rfft(white) / np.sqrt(np.maximum(freqs, 20.0)), n=n_samples).astype(np.float32)
            out += shaped / max(_rms(shaped), 1e-6)

        # Layer 2: Non-stationary acoustic event bursts (1-3 bursts of 0.6s-3.0s)
        if self.burst_files and rng.random() < eff_burst_prob:
            n_bursts = int(rng.integers(1, 4))
            for _ in range(n_bursts):
                b_len = min(n_samples, int(rng.integers(int(0.6 * self.sr), max(int(0.7 * self.sr), int(3.0 * self.sr)))))
                fp = self.burst_files[int(rng.integers(0, len(self.burst_files)))]
                b_wav = _read_random_segment(fp, b_len, rng, target_sr=self.sr)
                rb = _rms(b_wav)
                if rb > 1e-6:
                    b_wav = apply_half_hann_fade(b_wav / rb, fade_ms=30.0, sr=self.sr)
                    st = int(rng.integers(0, max(1, n_samples - b_len + 1)))
                    gain = float(rng.uniform(0.5, 1.8))
                    out[st : st + b_len] += b_wav * gain
                    meta["num_bursts"] += 1

        # Layer 3: Continuous background music / BGM
        if self.music_files and rng.random() < eff_bgm_prob:
            fp = self.music_files[int(rng.integers(0, len(self.music_files)))]
            mus = _read_random_segment(fp, n_samples, rng, target_sr=self.sr)
            rm = _rms(mus)
            if rm > 1e-6:
                gain = float(rng.uniform(0.4, 1.4))
                out += (mus / rm) * gain
                meta["has_bgm"] = True

        out_r = max(_rms(out), 1e-6)
        return np.ascontiguousarray((out / out_r) * 0.02, dtype=np.float32), meta
