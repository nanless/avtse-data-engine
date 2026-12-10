"""Quality-Gated, Scene-Stratified, Room-Coherent 3-Layer Natural Noise & BGM Bank.

Built from empirical forensic calibration across all real-world noise corpora on the host:
  1. **Real-World Natural Sources Only (Zero Screeches / Sirens / Jet Engines / Leaked Speech)**:
     - Layer 1 (Ambient Bed): `WHAM! Noise` (28k SF cafes/bars, official tr/cv/tt), `CHiME-4`
       (50h real cafe/street/pedestrian/bus), `DEMAND` (13 clean real office/meeting/living/cafe/street
       scenes), `QUT-NOISE` (real home/cafe/street), `OpenSLR28` real isotropic room tones, and
       whitelisted `manually_recorded_noises` (starbucks, AC, fan, rain, subway, taxi).
     - Layer 2 (Everyday Indoor Bursts): whitelisted `manually_recorded_noises` (keyboard, chair,
       door, footsteps, pen drop, table knock, writing) + whitelisted `freesound_downloaded_noises`
       (Keyboard, Mouse, Chair, Door, Knock, Click, Clap, Walk, clock, kitchen, Water, Bird) +
       strictly gated `pointsource_noises` — ZERO unfiltered AudioSet sirens/explosions/cows/chanting!
     - Layer 3 (Natural BGM): `MUSAN/music` parsed via `ANNOTATIONS` enforcing **strictly `vocal == N`**
       pure instrumental tracks across `rfm`, `fma`, `jamendo`, `fma-western-art`, `hd-classical`.
  2. **Zero Alphabetical Starvation & Zero Multi-Channel Split Leakage**: Full SHA-256 deterministic
     shuffling, official WHAM `tr/cv/tt`, CHiME-4 session-level split (preventing CH1..CH6 leakage),
     DEMAND scene-level split, and QUT session split.
  3. **Calibrated 80Hz HPF + 6-Metric Acoustic Gate**: Rejects clipping, dead silence, VAD zero-gaps,
     spiky door-slams masquerading as ambient, harsh >4kHz hiss (>15%), white-noise flatness (>0.45),
     and narrowband tonal buzz/sirens (>15 dB local prominence).
  4. **Zero-Click Equal-Power Crossfade Looping + Decoupled Same-Room Spatial Bus**: Every layer is
     independently calibrated to `target_ref_rms` and routed through the shared `RoomRIRBundle`.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import hashlib
from pathlib import Path
import re
from typing import Any
import warnings

import numpy as np
import scipy.signal as sig
import soundfile as sf

from avtse_curator.audio.dsp import apply_20hz_highpass, apply_half_hann_fade
from avtse_curator.dataset.acoustic_scenes import (
    AcousticSceneProfile,
    apply_air_absorption_shelf,
    apply_room_speaker_bandpass,
    generate_ou_gain_envelope,
)
from avtse_curator.dataset.rir_acoustics import RoomRIRBundle, convolve_rir_same_length
from scipy import ndimage

_AUDIO_EXTS = (".wav", ".flac", ".ogg")

_BLACKLIST_KEYWORDS = (
    "firecracker",
    "howling",
    "feedback",
    "whistle",
    "siren",
    "alarm",
    "ambulance",
    "gunshot",
    "explosion",
    "chainsaw",
    "scream",
    "yawning",
    "cough",
    "breathing",
    "breath_spit",
    "munching",
    "mislabeled",
    "quiet_conversation",
    "far_field",
    "thunder",
    "microphone_pop",
    "sound-bible",
    "omeeting",
)

_MANUAL_AMBIENT_WHITELIST = (
    "air_conditioning",
    "fan_sound",
    "starbucks",
    "subway",
    "airport",
    "rain",
    "road_noise",
    "taxi_interior",
    "wind",
)

_MANUAL_BURST_WHITELIST = (
    "laptop_keyboard",
    "mechanical_keyboard",
    "phone_touchscreen_typing",
    "chair_movement",
    "door_closing",
    "footstep",
    "object_movement",
    "pen_drop",
    "table_knocking",
    "writing",
)

_FREESOUND_BURST_WHITELIST = frozenset(
    {
        "keyboard",
        "mouse",
        "chair",
        "door",
        "knock",
        "click",
        "clap",
        "applause",
        "footstep",
        "walk",
        "clock",
        "kitchen",
        "frying",
        "toilet",
        "water",
        "rattle",
        "bird",
        "dog",
    }
)

# Clean DEMAND scenes (excludes OMEETING 78.7% speech, DLIVING 17.1% TV speech, NPARK 13.1% speech, DKITCHEN hiss, TMETRO/PSTATION hums!)
_DEMAND_CLEAN_CAT_MAP = {
    "dwashing": "home",
    "ohallway": "office",
    "ooffice": "office",
    "pcafeter": "cafe",
    "presto": "cafe",
    "scafe": "cafe",
    "spsquare": "street",
    "straffic": "street",
    "tbus": "street",
    "tcar": "street",
    "nfield": "room_tone",
    "nriver": "room_tone",
}

_CHIME4_CH_RE = re.compile(r"\.CH\d+$", re.IGNORECASE)


def _hash_key(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _split_for_key(key: str) -> str:
    h = int(_hash_key(key)[:8], 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "val"
    return "test"


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if x.size > 0 else 0.0


def _infer_ambient_category(fp: Path) -> str:
    low = str(fp).lower()
    for k, cat in _DEMAND_CLEAN_CAT_MAP.items():
        if k in low:
            return cat
    if any(k in low for k in ("wham", "starbucks", "_caf", "cafe", "resto", "restaurant")):
        return "cafe"
    if any(k in low for k in ("_str", "_ped", "_bus", "subway", "road_noise", "taxi", "street", "traffic", "airport", "car")):
        return "street"
    if any(k in low for k in ("air_conditioning", "fan_sound", "isotropic", "real_rirs", "room_tone", "rain")):
        return "room_tone"
    if any(k in low for k in ("office", "meeting", "hallway")):
        return "office"
    if any(k in low for k in ("home", "living", "kitchen")):
        return "home"
    return "office"


def _infer_burst_category(fp: Path) -> str:
    low = str(fp).lower()
    if any(k in low for k in ("keyboard", "mouse", "chair", "pen_drop", "writing", "table_knock", "object_movement", "typing", "click")):
        return "burst_office"
    if any(k in low for k in ("door", "knock", "kitchen", "frying", "water", "clock", "footstep", "walk", "clap", "toilet")):
        return "burst_home"
    if any(k in low for k in ("bird", "dog", "street", "car", "bus")):
        return "burst_street"
    return "burst_home"


def _is_blacklisted_path(fp: Path) -> bool:
    low = str(fp).lower()
    return any(bad in low for bad in _BLACKLIST_KEYWORDS)


def _passes_split_filter(fp: Path, base_dir: Path, split: str) -> bool:
    if split == "all":
        return True
    parts_low = [pt.lower() for pt in fp.parts]
    # 1. Official WHAM! tr / cv / tt split
    if "wham_noise" in parts_low or "wham-noise" in parts_low:
        if "tr" in parts_low:
            return split == "train"
        if "cv" in parts_low:
            return split == "val"
        if "tt" in parts_low:
            return split == "test"
    # 2. CHiME-4 multi-channel: group `.CH1..CH6` by session stem with balanced 80/10/10 split (even across 17 sessions!)
    if "chime4" in str(base_dir).lower():
        sess = _CHIME4_CH_RE.sub("", fp.stem)
        # Deterministic session-level bucket ensuring train/val/test all get real CHiME-4 sessions with 0 channel leak
        h_mod = int(_hash_key(f"chime4_sess/{sess}")[:8], 16) % 10
        if h_mod < 8:
            return split == "train"
        if h_mod == 8:
            return split == "val"
        return split == "test"
    # 3. DEMAND 16-channel: split by scene folder (all 16 channels stay together!)
    rel = fp.relative_to(base_dir)
    if len(rel.parts) >= 2 and rel.parts[0].lower() in _DEMAND_CLEAN_CAT_MAP:
        return _split_for_key(f"demand_scene/{rel.parts[0].lower()}") == split
    # 4. QUT-NOISE: split by recording session (`*-1` train vs `*-2` test/val)
    if "qut" in str(base_dir).lower():
        stem_u = fp.stem.upper()
        if "-2" in stem_u:
            return split in ("val", "test")
        return split == "train"
    # 5. manually_recorded_noises: strip device suffix (`_Mac`, `_iOS`, `_android`, `_win`, `_recorder`)
    #    so simultaneous multi-device recordings of the same scene NEVER leak across train/val/test!
    if "manually_recorded_noises" in str(base_dir).lower():
        base_scene = re.sub(r"_(mac|ios|android|win|recorder)(_\d+)?$", "", fp.stem, flags=re.IGNORECASE)
        return _split_for_key(f"manual_scene/{base_scene.lower()}") == split
    return _split_for_key(f"{base_dir.name}/{rel}") == split


def _scan_balanced_split_files(
    dirs: Sequence[str | Path],
    split: str,
    *,
    max_files_per_dir: int = 2500,
    is_ambient: bool = False,
    is_burst: bool = False,
) -> list[Path]:
    """Scan ALL directories with semantic whitelisting + SHA-256 deterministic shuffling (zero alphabetical bias)."""
    all_out: list[Path] = []
    for d in dirs:
        p = Path(d)
        if not p.is_dir() and p.parent.is_dir():
            alt = p.parent / p.parent.name / p.name
            if alt.is_dir():
                p = alt
        if not p.is_dir():
            warnings.warn(f"ThreeLayerNoiseBank: configured noise directory not found: {d}", RuntimeWarning, stacklevel=3)
            continue
        p_low = str(p).lower()
        is_manual = "manually_recorded_noises" in p_low
        is_freesound = "freesound_downloaded_noises" in p_low
        is_demand = "demand-noise" in p_low
        is_rirs_iso = "real_rirs_isotropic_noises" in p_low
        is_dns5 = "dns5" in p_low

        dir_cands: list[tuple[str, Path]] = []
        for fp in p.rglob("*"):
            if not fp.is_file() or fp.suffix.lower() not in _AUDIO_EXTS:
                continue
            rel = fp.relative_to(p)
            # Avoid duplicate `segments_10s/` copies when full original recordings exist
            if "segments_10s" in rel.parts and not is_freesound:
                continue
            if is_rirs_iso and "noise" not in fp.name.lower():
                continue
            if is_dns5 and fp.name.lower().startswith("door_"):
                continue
            if _is_blacklisted_path(fp):
                continue
            # Keep only clean DEMAND scenes (exclude DKITCHEN/TMETRO/PSTATION) & ch01..ch04 to avoid 16x dupes
            if is_demand:
                if len(rel.parts) < 2 or rel.parts[0].lower() not in _DEMAND_CLEAN_CAT_MAP:
                    continue
                if fp.stem.lower() not in ("ch01", "ch02", "ch03", "ch04"):
                    continue
            # Strictly whitelist clean ambient vs everyday indoor burst categories in manually_recorded_noises
            if is_manual:
                nm = str(rel).lower()
                if is_ambient and not any(w in nm for w in _MANUAL_AMBIENT_WHITELIST):
                    continue
                if is_burst and not any(w in nm for w in _MANUAL_BURST_WHITELIST):
                    continue
            # Strictly whitelist clean everyday indoor event folders in freesound_downloaded_noises
            if is_freesound and is_burst:
                folder_hit = any(pt.lower() in _FREESOUND_BURST_WHITELIST for pt in rel.parts[:-1])
                if not folder_hit:
                    continue
            if not _passes_split_filter(fp, p, split):
                continue
            dir_cands.append((_hash_key(f"{p.name}/{rel}"), fp))

        if not dir_cands:
            warnings.warn(
                f"ThreeLayerNoiseBank: 0 audio files found in {p} for split={split!r}",
                RuntimeWarning,
                stacklevel=3,
            )
            continue
        dir_cands.sort(key=lambda t: t[0])
        chosen = [fp for _, fp in dir_cands[: max(1, int(max_files_per_dir))]]
        all_out.extend(chosen)
    return all_out


def _parse_musan_instrumental_map(music_files: Sequence[Path]) -> dict[Path, bool]:
    """Read MUSAN `ANNOTATIONS` (`track_id genre Y/N artist`) to strictly isolate pure instrumental (`N`) tracks."""
    annot_cache: dict[Path, dict[str, bool]] = {}
    out: dict[Path, bool] = {}
    for fp in music_files:
        parent = fp.parent
        if parent not in annot_cache:
            mp: dict[str, bool] = {}
            af = parent / "ANNOTATIONS"
            if af.is_file():
                for line in af.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        mp[parts[0]] = parts[2].upper() == "N"
            annot_cache[parent] = mp
        mp = annot_cache[parent]
        if fp.stem in mp:
            out[fp] = mp[fp.stem]
        else:
            out[fp] = parent.name.lower() in ("rfm", "hd-classical", "fma-western-art")
    return out


def _crossfade_loop_to_length(
    mono: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    *,
    sr: int = 16000,
    xfade_sec: float = 0.80,
) -> np.ndarray:
    """Extend short audio to `n_samples` via equal-power sin/cos crossfade (zero clicks or tile periodicity!)."""
    src = np.asarray(mono, dtype=np.float32).reshape(-1)
    if src.size == 0:
        return np.zeros(n_samples, dtype=np.float32)
    if src.size >= n_samples:
        st = int(rng.integers(0, src.size - n_samples + 1))
        return np.ascontiguousarray(src[st : st + n_samples], dtype=np.float32)
    xf = min(int(round(xfade_sec * sr)), src.size // 3)
    if xf < 32:
        reps = (n_samples + src.size - 1) // src.size
        return np.ascontiguousarray(np.tile(src, reps)[:n_samples], dtype=np.float32)
    t_ax = np.linspace(0.0, 0.5 * np.pi, xf, dtype=np.float32)
    fade_in = np.sin(t_ax)
    fade_out = np.cos(t_ax)
    out = src.copy()
    while out.size < n_samples:
        max_shift = max(1, src.size // 4)
        shift = int(rng.integers(0, max_shift))
        nxt = np.roll(src, -shift)
        blended = out[-xf:] * fade_out + nxt[:xf] * fade_in
        out = np.concatenate([out[:-xf], blended, nxt[xf:]], axis=0)
    return np.ascontiguousarray(out[:n_samples], dtype=np.float32)


def _extract_active_burst_window(mono: np.ndarray, n_samples: int, rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    """For burst clips, locate the highest-activity natural window (avoiding silent tails amplified by +40dB!)."""
    src = np.asarray(mono, dtype=np.float32).reshape(-1)
    if src.size <= n_samples:
        return _crossfade_loop_to_length(src, n_samples, rng, sr=sr)
    step = max(400, int(0.10 * sr))
    best_e = -1.0
    best_st = 0
    for st in range(0, src.size - n_samples + 1, step):
        e = float(np.mean(src[st : st + n_samples].astype(np.float64) ** 2))
        if e > best_e:
            best_e = e
            best_st = st
    # Add small +-0.15s natural jitter around the active event center
    jit = int(rng.integers(-int(0.15 * sr), int(0.15 * sr) + 1))
    st_f = int(np.clip(best_st + jit, 0, src.size - n_samples))
    return np.ascontiguousarray(src[st_f : st_f + n_samples], dtype=np.float32)


def _read_random_segment(
    path: Path,
    n_samples: int,
    rng: np.random.Generator,
    *,
    target_sr: int = 16000,
    kind: str = "ambient",
) -> np.ndarray:
    try:
        with sf.SoundFile(str(path)) as f:
            sr_in = int(f.samplerate)
            total_f = int(f.frames)
            if total_f <= 0 or sr_in <= 0:
                return np.zeros(n_samples, dtype=np.float32)
            # For burst clips up to 15s, read full file to find the active event window cleanly
            if kind == "burst" and total_f <= int(15 * sr_in):
                raw = f.read(dtype="float32", always_2d=True)
            else:
                need_in = max(1, int(round(n_samples * (sr_in / float(target_sr)))))
                if total_f > need_in:
                    pad_edge = min(int(0.5 * sr_in), (total_f - need_in) // 4)
                    lo = pad_edge
                    hi = max(lo + 1, total_f - need_in - pad_edge + 1)
                    st = int(rng.integers(lo, hi))
                    f.seek(st)
                    raw = f.read(frames=need_in, dtype="float32", always_2d=True)
                else:
                    raw = f.read(dtype="float32", always_2d=True)
    except Exception:
        return np.zeros(n_samples, dtype=np.float32)
    mono = raw[:, 0].astype(np.float32) if raw.shape[1] > 0 else np.zeros(0, dtype=np.float32)
    if not np.all(np.isfinite(mono)):
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if sr_in != int(target_sr) and mono.size > 0:
        g = int(np.gcd(sr_in, int(target_sr)))
        mono = sig.resample_poly(mono, int(target_sr) // g, sr_in // g).astype(np.float32)
    if mono.size == 0:
        return np.zeros(n_samples, dtype=np.float32)
    # 80 Hz zero-phase HPF removes DEMAND/RIRS sub-bass wind/HVAC rumble while preserving natural warmth!
    cutoff = 80.0 if kind != "bgm" else 35.0
    mono = apply_20hz_highpass(mono, cutoff_hz=cutoff, sr=target_sr)
    if kind == "burst":
        return _extract_active_burst_window(mono, n_samples, rng, sr=target_sr)
    return _crossfade_loop_to_length(mono, n_samples, rng, sr=target_sr)


def _passes_acoustic_quality_gate(
    wav: np.ndarray,
    *,
    kind: str,  # "ambient" | "burst" | "bgm"
    sr: int = 16000,
) -> bool:
    """Calibrated 6-metric acoustic screen eliminating sirens, hiss, buzz, door-slam beds, clipping & VAD zero-gaps."""
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if x.size < 1600:
        return False
    r = float(np.sqrt(np.mean(x * x)))
    rms_dbfs = 20.0 * float(np.log10(max(r, 1e-12)))
    if rms_dbfs < (-68.0 if kind == "ambient" else -46.0):
        return False
    # 1. Zero clipping
    if float(np.mean(np.abs(x) >= 0.99)) > (0.0008 if kind != "burst" else 0.0020):
        return False
    # 2. Crest factor & stationarity (rejects door slams / firecrackers / VAD cut-zero pops in ambient!)
    p999 = float(np.percentile(np.abs(x), 99.9))
    crest_db = 20.0 * float(np.log10(max(p999, 1e-9) / max(r, 1e-9)))
    if kind == "ambient" and crest_db > 19.5:
        return False
    if kind == "burst" and crest_db > 24.5:
        return False
    win = max(400, int(0.050 * sr))  # 50ms frames
    n_w = x.size // win
    if n_w >= 8:
        blocks = x[: n_w * win].reshape(n_w, win)
        b_rms_db = 20.0 * np.log10(np.sqrt(np.mean(blocks**2, axis=1) + 1e-12))
        p95_db = float(np.percentile(b_rms_db, 95))
        p10_db = float(np.percentile(b_rms_db, 10))
        sil_frac = float(np.mean(b_rms_db < (p95_db - 25.0)))
        max_jump = float(np.max(np.abs(np.diff(b_rms_db)))) if len(b_rms_db) > 1 else 0.0
        if kind == "ambient":
            if (p95_db - p10_db) > 18.0 or sil_frac > 0.08 or max_jump > 18.0:
                return False
        elif kind == "burst":
            if sil_frac > 0.50:
                return False
    # 3. Spectral naturalness (rejects >4kHz screech, white-noise hiss, and narrowband tonal hum/sirens!)
    sub = x[: min(x.size, 4 * sr)]
    spec = np.abs(np.fft.rfft(sub * np.hanning(sub.size))) ** 2 + 1e-18
    freqs = np.fft.rfftfreq(sub.size, d=1.0 / float(sr))
    tot_e = float(np.sum(spec))
    hf_ratio = float(np.sum(spec[freqs >= 4000.0]) / tot_e)
    if kind == "ambient" and hf_ratio > 0.16:
        return False
    if kind == "burst" and hf_ratio > 0.26:
        return False
    hi_m = freqs >= 300.0
    if np.any(hi_m):
        s_hi = spec[hi_m]
        flat300 = float(np.exp(np.mean(np.log(s_hi))) / max(float(np.mean(s_hi)), 1e-18))
        if kind == "ambient" and flat300 > 0.45:
            return False
        if kind == "burst" and flat300 > 0.55:
            return False
    # Local tonal prominence vs +-234 Hz neighborhood (catches 500Hz buzz / 4.2kHz whistle / sirens without 1/f bias!)
    if kind != "bgm":
        f_min = 250.0 if kind == "ambient" else 900.0
        t_m = freqs >= f_min
        if int(np.sum(t_m)) >= 64:
            sdb = 10.0 * np.log10(spec[t_m])
            k_rad = max(8, int(round(200.0 / max(freqs[1] if len(freqs) > 1 else 1.0, 1e-3))))
            cs = sdb[::8]
            kr = max(3, k_rad // 8)
            base = ndimage.median_filter(cs, size=2 * kr + 1, mode="nearest")
            prom_max = float(np.max(cs - base)) if len(cs) > 0 else 0.0
            if prom_max > (16.0 if kind == "ambient" else 18.0):
                return False
    return True


def discover_default_natural_noise_dirs(
    noise_root: str | Path = "/root/group-shared/voiceprint/data/noise",
) -> dict[str, list[Path]]:
    """Auto-discover the highest-realism natural ambient, everyday indoor burst, and instrumental BGM corpora.

    Deliberately EXCLUDES unfiltered `DNS5` (only 12.7% pass, 5k door slams & leaked speech) and
    `AudioSet_balanced_nohuman` (sirens, jet engines, cows, mantra chanting)!
    """
    nr = Path(noise_root)
    amb_candidates = [
        nr / "wham-noise" / "wham_noise",
        nr / "chime4noise" / "backgrounds_wav",
        nr / "DEMAND-noise",
        nr / "QUT-noise" / "QUT-NOISE",
        nr / "rirs_noises" / "RIRS_NOISES" / "real_rirs_isotropic_noises",
        nr / "manually_recorded_noises",
    ]
    burst_candidates = [
        nr / "manually_recorded_noises",
        nr / "freesound_downloaded_noises",
        nr / "rirs_noises" / "RIRS_NOISES" / "pointsource_noises",
    ]
    music_candidates = [
        nr / "musan" / "musan" / "music",
    ]
    return {
        "ambient_dirs": [p for p in amb_candidates if p.is_dir()],
        "burst_dirs": [p for p in burst_candidates if p.is_dir()],
        "music_dirs": [p for p in music_candidates if p.is_dir()],
    }


class ThreeLayerNoiseBank:
    """Split-isolated, quality-gated, scene-stratified & room-coherent 3-layer natural noise bank."""

    def __init__(
        self,
        *,
        ambient_dirs: Sequence[str | Path] = (),
        burst_dirs: Sequence[str | Path] = (),
        music_dirs: Sequence[str | Path] = (),
        split: str = "train",
        sr: int = 16000,
        burst_prob: float = 0.32,
        bgm_prob: float = 0.16,
        max_files_per_layer: int = 3000,
        enable_quality_gate: bool = True,
    ) -> None:
        if split not in ("train", "val", "test", "all"):
            raise ValueError(f"split must be 'train', 'val', 'test', or 'all', got {split!r}")
        self.split = split
        self.sr = int(sr)
        self.burst_prob = float(burst_prob)
        self.bgm_prob = float(bgm_prob)
        self.enable_quality_gate = bool(enable_quality_gate)

        self.ambient_files = _scan_balanced_split_files(
            ambient_dirs, split, max_files_per_dir=max_files_per_layer, is_ambient=True
        )
        self.burst_files = _scan_balanced_split_files(
            burst_dirs, split, max_files_per_dir=max_files_per_layer, is_burst=True
        )
        self.music_files = _scan_balanced_split_files(
            music_dirs, split, max_files_per_dir=max_files_per_layer
        )

        self.ambient_by_cat: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
        for fp in self.ambient_files:
            cat = _infer_ambient_category(fp)
            corp = fp.parent.parent.name if len(fp.parents) >= 2 else fp.parent.name
            self.ambient_by_cat[cat][corp].append(fp)

        self.burst_by_cat: dict[str, list[Path]] = defaultdict(list)
        for fp in self.burst_files:
            self.burst_by_cat[_infer_burst_category(fp)].append(fp)

        inst_map = _parse_musan_instrumental_map(self.music_files)
        self.music_instrumental: list[Path] = [fp for fp in self.music_files if inst_map.get(fp, False)]
        self.music_rfm_inst: list[Path] = [fp for fp in self.music_instrumental if fp.parent.name.lower() == "rfm"]
        self.music_vocal: list[Path] = [fp for fp in self.music_files if not inst_map.get(fp, False)]

    @property
    def has_any_real_audio(self) -> bool:
        return bool(self.ambient_files or self.burst_files or self.music_files)

    def _pick_ambient_candidate(
        self, rng: np.random.Generator, categories: Sequence[str] | None = None
    ) -> tuple[Path | None, str]:
        if not self.ambient_files:
            return None, "synthetic"
        avail_cats = [c for c in (categories or list(self.ambient_by_cat.keys())) if self.ambient_by_cat.get(c)]
        if not avail_cats:
            avail_cats = [c for c, cmap in self.ambient_by_cat.items() if cmap]
        if not avail_cats:
            return self.ambient_files[int(rng.integers(0, len(self.ambient_files)))], "generic"
        cat = avail_cats[int(rng.integers(0, len(avail_cats)))]
        corp_map = self.ambient_by_cat[cat]
        corps = sorted(corp_map.keys())
        cw = np.array([np.sqrt(float(len(corp_map[c]))) for c in corps], dtype=np.float64)
        cw /= max(float(np.sum(cw)), 1e-8)
        chosen_corp = corps[int(rng.choice(len(corps), p=cw))]
        flist = corp_map[chosen_corp]
        return flist[int(rng.integers(0, len(flist)))], cat

    def _pick_burst_candidate(
        self, rng: np.random.Generator, categories: Sequence[str] | None = None
    ) -> Path | None:
        if not self.burst_files:
            return None
        avail = [c for c in (categories or list(self.burst_by_cat.keys())) if self.burst_by_cat.get(c)]
        if avail:
            cat = avail[int(rng.integers(0, len(avail)))]
            flist = self.burst_by_cat[cat]
            return flist[int(rng.integers(0, len(flist)))]
        return self.burst_files[int(rng.integers(0, len(self.burst_files)))]

    def _pick_music_candidate(
        self, rng: np.random.Generator, *, prefer_instrumental: bool = True
    ) -> Path | None:
        if not self.music_files:
            return None
        if prefer_instrumental and self.music_instrumental:
            # Favor RFM modern instrumental (cafe/living-room feel!) 45% of the time when available
            if self.music_rfm_inst and rng.random() < 0.45:
                return self.music_rfm_inst[int(rng.integers(0, len(self.music_rfm_inst)))]
            return self.music_instrumental[int(rng.integers(0, len(self.music_instrumental)))]
        return self.music_files[int(rng.integers(0, len(self.music_files)))]

    def _sample_clean_segment(
        self,
        rng: np.random.Generator,
        n_samples: int,
        *,
        kind: str,
        categories: Sequence[str] | None = None,
        prefer_instrumental: bool = True,
        max_tries: int = 10,
    ) -> tuple[np.ndarray, Path | None, str]:
        fallback_wav: np.ndarray | None = None
        fallback_fp: Path | None = None
        fallback_cat = "generic"
        for _ in range(max_tries):
            if kind == "ambient":
                fp, cat = self._pick_ambient_candidate(rng, categories)
            elif kind == "burst":
                fp, cat = self._pick_burst_candidate(rng, categories), "burst"
            else:
                fp, cat = self._pick_music_candidate(rng, prefer_instrumental=prefer_instrumental), "bgm"
            if fp is None:
                return np.zeros(n_samples, dtype=np.float32), None, "none"
            wav = _read_random_segment(fp, n_samples, rng, target_sr=self.sr, kind=kind)
            if fallback_wav is None and _rms(wav) > 1e-6:
                fallback_wav, fallback_fp, fallback_cat = wav, fp, cat
            if (not self.enable_quality_gate) or _passes_acoustic_quality_gate(wav, kind=kind, sr=self.sr):
                return wav, fp, cat
        if fallback_wav is not None:
            return fallback_wav, fallback_fp, fallback_cat
        return np.zeros(n_samples, dtype=np.float32), None, "none"

    def sample_spatial_noise_bus(
        self,
        rng: np.random.Generator,
        n_samples: int,
        *,
        target_ref_rms: float,
        snr_db: float,
        scene: AcousticSceneProfile | None = None,
        rir_bundle: RoomRIRBundle | None = None,
        burst_prob_override: float | None = None,
        bgm_prob_override: float | None = None,
        allow_vocal_bgm: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Render decoupled, room-coherent Ambient + Burst + BGM bus directly calibrated to `target_ref_rms`."""
        ref_r = max(float(target_ref_rms), 1e-4)
        amb_cats = scene.ambient_categories if scene is not None else None
        bst_cats = scene.burst_categories if scene is not None else None
        eff_burst_p = (
            float(burst_prob_override)
            if burst_prob_override is not None
            else (scene.burst_prob if scene is not None else self.burst_prob)
        )
        eff_bgm_p = (
            float(bgm_prob_override)
            if bgm_prob_override is not None
            else (scene.bgm_prob if scene is not None else self.bgm_prob)
        )
        bgm_mode = scene.bgm_mode if scene is not None else "in_room_speaker"
        sbr_range = scene.sbr_db_range if scene is not None else (11.0, 19.0)
        burst_pk_range = scene.burst_peak_rel_target_db if scene is not None else (-13.0, -4.0)
        amb_hf_rng = scene.ambient_hf_rolloff_db if scene is not None else (1.5, 4.0)
        diff_wet = scene.diffuse_ambient_wet if scene is not None else 0.22

        meta: dict[str, Any] = {
            "has_real_ambient": False,
            "ambient_category": "synthetic",
            "ambient_file": None,
            "num_bursts": 0,
            "burst_files": [],
            "has_bgm": False,
            "bgm_file": None,
            "bgm_mode": bgm_mode,
        }

        # --- Layer 1: Smooth Real Ambient Bed + Subtle Room Air Cohesion + Organic OU Breathing ---
        amb_wav, amb_fp, amb_cat = self._sample_clean_segment(
            rng, n_samples, kind="ambient", categories=amb_cats
        )
        if amb_fp is not None and _rms(amb_wav) > 1e-6:
            meta["has_real_ambient"] = True
            meta["ambient_category"] = amb_cat
            meta["ambient_file"] = amb_fp.name
        else:
            white = rng.standard_normal(n_samples).astype(np.float32)
            freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(self.sr))
            amb_wav = np.fft.irfft(np.fft.rfft(white) / np.sqrt(np.maximum(freqs, 25.0)), n=n_samples).astype(np.float32)
            amb_wav = apply_20hz_highpass(amb_wav, cutoff_hz=80.0, sr=self.sr)

        if rir_bundle is not None and rir_bundle.diffuse_late_rir is not None and diff_wet > 0.0:
            amb_wet = convolve_rir_same_length(amb_wav, rir_bundle.diffuse_late_rir)
            amb_wav = ((1.0 - diff_wet) * amb_wav + diff_wet * amb_wet).astype(np.float32)
        amb_wav = apply_air_absorption_shelf(
            amb_wav, rolloff_db=float(rng.uniform(*amb_hf_rng)), fc_hz=3500.0, sr=self.sr
        )
        amb_wav *= generate_ou_gain_envelope(rng, n_samples, sr=self.sr, std_db=1.3, tau_sec=5.0)
        desired_amb_rms = ref_r / (10.0 ** (float(snr_db) / 20.0))
        amb_bus = (amb_wav * (desired_amb_rms / max(_rms(amb_wav), 1e-6))).astype(np.float32)

        # --- Layer 2: Natural Same-Room Everyday Bursts (Peak-Aware, Soft Fade, Spaced >= 2.8s!) ---
        burst_bus = np.zeros(n_samples, dtype=np.float32)
        if self.burst_files and eff_burst_p > 0.0 and rng.random() < eff_burst_p:
            n_bursts = int(rng.choice([1, 2], p=[0.65, 0.35]))
            min_gap_samps = int(2.8 * self.sr)
            placed_centers: list[int] = []
            for b_i in range(n_bursts):
                b_len = min(n_samples, int(rng.integers(int(0.75 * self.sr), max(int(0.9 * self.sr), int(2.1 * self.sr)))))
                b_wav, b_fp, _ = self._sample_clean_segment(rng, b_len, kind="burst", categories=bst_cats)
                if b_fp is None or _rms(b_wav) < 1e-6:
                    continue
                b_wav = apply_half_hann_fade(b_wav, fade_ms=float(rng.uniform(90.0, 150.0)), sr=self.sr)
                b_padded = np.pad(b_wav, (0, min(int(0.6 * self.sr), n_samples)), mode="constant")
                if rir_bundle is not None and rir_bundle.burst_rirs:
                    b_rir = rir_bundle.burst_rirs[b_i % len(rir_bundle.burst_rirs)]
                    b_padded = convolve_rir_same_length(b_padded, b_rir)
                b_padded = apply_air_absorption_shelf(
                    b_padded, rolloff_db=float(rng.uniform(2.0, 4.5)), fc_hz=3200.0, sr=self.sr
                )
                # Peak-Aware calibration + hard ceiling (+6 dB above target RMS max!)
                pk99 = max(float(np.percentile(np.abs(b_padded), 99.0)), 1e-6)
                target_pk_db = float(rng.uniform(*burst_pk_range))
                desired_pk = (ref_r * 2.5) * (10.0 ** (target_pk_db / 20.0))
                b_scaled = (b_padded * (desired_pk / pk99)).astype(np.float32)
                max_abs_cap = ref_r * (10.0 ** (6.0 / 20.0))
                if float(np.max(np.abs(b_scaled))) > max_abs_cap:
                    b_scaled *= float(max_abs_cap / max(float(np.max(np.abs(b_scaled))), 1e-6))

                st = -1
                max_st = max(1, n_samples - len(b_scaled) + 1)
                for _ in range(12):
                    cand_st = int(rng.integers(0, max_st))
                    ctr = cand_st + len(b_scaled) // 2
                    if all(abs(ctr - pc) >= min_gap_samps for pc in placed_centers):
                        st = cand_st
                        placed_centers.append(ctr)
                        break
                if st >= 0:
                    seg_n = min(len(b_scaled), n_samples - st)
                    burst_bus[st : st + seg_n] += b_scaled[:seg_n]
                    meta["num_bursts"] += 1
                    meta["burst_files"].append(b_fp.name)

        # --- Layer 3: Same-Room Speaker-Filtered Pure Instrumental BGM (Zero Vocal Pollution!) ---
        bgm_bus = np.zeros(n_samples, dtype=np.float32)
        if self.music_files and bgm_mode != "none" and eff_bgm_p > 0.0 and rng.random() < eff_bgm_p:
            m_wav, m_fp, _ = self._sample_clean_segment(
                rng, n_samples, kind="bgm", prefer_instrumental=(not allow_vocal_bgm)
            )
            if m_fp is not None and _rms(m_wav) > 1e-6:
                m_wav = apply_room_speaker_bandpass(m_wav, mode=bgm_mode, sr=self.sr)
                if rir_bundle is not None and rir_bundle.bgm_speaker_rir is not None:
                    m_wav = convolve_rir_same_length(m_wav, rir_bundle.bgm_speaker_rir)
                m_wav *= generate_ou_gain_envelope(rng, n_samples, sr=self.sr, std_db=1.0, tau_sec=6.0)
                if rng.random() < 0.25 and n_samples >= int(4.0 * self.sr):
                    f_len = int(rng.uniform(1.2, 2.5) * self.sr)
                    t_f = np.linspace(0.0, 0.5 * np.pi, f_len, dtype=np.float32)
                    if rng.random() < 0.5:
                        m_wav[:f_len] *= np.sin(t_f) ** 2
                    else:
                        m_wav[-f_len:] *= np.cos(t_f) ** 2
                sbr_db = float(rng.uniform(*sbr_range))
                desired_bgm_rms = ref_r / (10.0 ** (sbr_db / 20.0))
                bgm_bus = (m_wav * (desired_bgm_rms / max(_rms(m_wav), 1e-6))).astype(np.float32)
                meta["has_bgm"] = True
                meta["bgm_file"] = m_fp.name

        total_bus = (amb_bus + burst_bus + bgm_bus).astype(np.float32)
        return np.ascontiguousarray(total_bus, dtype=np.float32), meta

    def sample_episode_noise(
        self,
        rng: np.random.Generator,
        n_samples: int,
        *,
        bgm_prob_override: float | None = None,
        burst_prob_override: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Backward-compatible wrapper returning a unit-scaled (~0.02 RMS) natural 3-layer noise track."""
        bus, meta = self.sample_spatial_noise_bus(
            rng,
            n_samples,
            target_ref_rms=0.06,
            snr_db=10.0,
            scene=None,
            rir_bundle=None,
            burst_prob_override=burst_prob_override,
            bgm_prob_override=bgm_prob_override,
        )
        r = max(_rms(bus), 1e-6)
        return np.ascontiguousarray((bus / r) * 0.02, dtype=np.float32), meta
