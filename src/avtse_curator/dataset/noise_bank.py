"""Quality-Gated, Scene-Stratified, Room-Coherent 3-Layer Natural Noise & BGM Bank.

Eliminates every acoustic artifact that makes synthetic mixes sound "fake, harsh, or stitched-on":
  1. **Zero Alphabetical Starvation**: Scans all files across every configured corpus, splits
     deterministically via SHA-256 (honoring official `WHAM! tr/cv/tt` and `DEMAND` scene splits!),
     hash-shuffles the full pool, and balances across corpora so `WHAM!`, `DEMAND`, `CHiME-4`,
     `QUT`, `manually_recorded_noises`, `OpenSLR28`, `MUSAN`, and `DNS5` all contribute naturally.
  2. **5-Metric Acoustic Quality Screening + Blacklist**: Rejects clipped files, dead silence,
     spiky non-stationary files masquerading as ambient beds, harsh HF electronic screeches, and
     absurd sound effects (`firecracker`, `howling`, `whistle`, `siren`, `alarm`, `gunshot`).
  3. **MUSAN `ANNOTATIONS` Instrumental Priority**: Reads `ANNOTATIONS` to prefer mellow
     instrumental background music (`hd-classical`, `fma-western-art`, `rfm`, instrumental `jamendo/fma`)
     instead of loud vocal/experimental rock tracks.
  4. **Zero-Click Equal-Power Crossfade Looping**: Replaces raw `np.tile` with 0.8s sin/cos
     equal-power crossfade + randomized offset jitter.
  5. **Decoupled Room-Coherent Spatial Bus (`sample_spatial_noise_bus`)**: Renders Ambient
     (organic OU breathing envelope + subtle room diffuse tail + air absorption), Bursts
     (peak-aware gentle scaling + 100ms soft fade + same-room `burst_rirs`), and BGM (speaker
     bandpass + same-room `bgm_speaker_rir` + independent SBR + optional natural fade-in/out)
     independently anchored to target speech RMS — zero `out / out_r` pumping and zero dry paste-on!
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import hashlib
from pathlib import Path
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

_AUDIO_EXTS = (".wav", ".flac", ".ogg")

_BLACKLIST_KEYWORDS = (
    "firecracker",
    "howling",
    "feedback",
    "whistle",
    "siren",
    "alarm",
    "gunshot",
    "explosion",
    "chainsaw",
    "scream",
    "yawning",
    "cough",
    "breathing",
    "quiet_conversation",
    "far_field_voice",
)

_DEMAND_CAT_MAP = {
    "dkitchen": "home",
    "dliving": "home",
    "dwashing": "home",
    "ohallway": "office",
    "omeeting": "office",
    "ooffice": "office",
    "pcafeter": "cafe",
    "presto": "cafe",
    "scafe": "cafe",
    "pstation": "street",
    "spsquare": "street",
    "straffic": "street",
    "tbus": "street",
    "tcar": "street",
    "tmetro": "street",
    "nfield": "room_tone",
    "npark": "street",
    "nriver": "room_tone",
}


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
    for k, cat in _DEMAND_CAT_MAP.items():
        if k in low:
            return cat
    if any(k in low for k in ("wham", "starbucks", "_caf.", "cafe", "resto", "restaurant")):
        return "cafe"
    if any(k in low for k in ("_str.", "_ped.", "_bus.", "subway", "road_noise", "taxi", "street", "traffic", "airport", "car")):
        return "street"
    if any(k in low for k in ("air_conditioning", "fan_sound", "isotropic", "real_rirs", "room_tone", "office", "meeting")):
        return "room_tone" if ("air_conditioning" in low or "fan_sound" in low or "isotropic" in low) else "office"
    if any(k in low for k in ("home", "living", "kitchen")):
        return "home"
    return "office"


def _infer_burst_category(fp: Path) -> str:
    low = str(fp).lower()
    if any(k in low for k in ("keyboard", "chair", "pen_drop", "writing", "table_knocking", "object_movement", "typing")):
        return "burst_office"
    if any(k in low for k in ("door", "dishes", "cup", "footstep", "clock", "page")):
        return "burst_home"
    if any(k in low for k in ("street", "horn", "brake", "car", "bus")):
        return "burst_street"
    return "burst_home"


def _is_blacklisted_path(fp: Path) -> bool:
    name_low = fp.name.lower()
    return any(bad in name_low for bad in _BLACKLIST_KEYWORDS)


def _passes_split_filter(fp: Path, base_dir: Path, split: str) -> bool:
    if split == "all":
        return True
    parts_low = [pt.lower() for pt in fp.parts]
    # 1. Honor official WHAM! tr / cv / tt directories (zero split leakage!)
    if "wham_noise" in parts_low or "wham-noise" in parts_low:
        if "tr" in parts_low:
            return split == "train"
        if "cv" in parts_low:
            return split == "val"
        if "tt" in parts_low:
            return split == "test"
    # 2. DEMAND 16-channel scenes: split by parent scene folder (or channel chunks) to prevent channel leakage!
    rel = fp.relative_to(base_dir)
    if len(rel.parts) >= 2 and rel.parts[0].lower() in _DEMAND_CAT_MAP:
        # Split DEMAND strictly by physical scene folder so 16 mic channels of the same room NEVER leak!
        return _split_for_key(f"demand_scene/{rel.parts[0].lower()}") == split
    return _split_for_key(f"{base_dir.name}/{rel}") == split


def _scan_balanced_split_files(
    dirs: Sequence[str | Path],
    split: str,
    *,
    max_files_per_dir: int = 2500,
    is_ambient: bool = False,
    is_burst: bool = False,
) -> list[Path]:
    """Scan ALL directories with SHA-256 deterministic shuffling so NO corpus is alphabetically starved."""
    all_out: list[Path] = []
    for d in dirs:
        p = Path(d)
        # Auto-resolve nested OpenSLR MUSAN layout (`.../musan/music` -> `.../musan/musan/music`)
        if not p.is_dir() and p.parent.is_dir():
            alt = p.parent / p.parent.name / p.name
            if alt.is_dir():
                p = alt
        if not p.is_dir():
            warnings.warn(f"ThreeLayerNoiseBank: configured noise directory not found: {d}", RuntimeWarning, stacklevel=3)
            continue
        dir_cands: list[tuple[str, Path]] = []
        for fp in p.rglob("*"):
            if not fp.is_file() or fp.suffix.lower() not in _AUDIO_EXTS:
                continue
            # Skip already-segmented duplicate copies (`segments_10s/`) when full originals exist alongside
            if "segments_10s" in fp.parts and len(fp.relative_to(p).parts) >= 2:
                continue
            # For real_rirs_isotropic_noises, keep only actual `noise` WAVs (not RIR impulses!)
            if "real_rirs_isotropic_noises" in str(p).lower() and "noise" not in fp.name.lower():
                continue
            if _is_blacklisted_path(fp):
                continue
            # Skip non-ambient short burst recordings if scanning manually_recorded_noises as ambient
            if is_ambient and "manually_recorded_noises" in str(fp).lower():
                if any(k in fp.name.lower() for k in ("keyboard", "chair", "door", "footstep", "object", "pen_drop", "table_knocking", "writing", "microphone_pop")):
                    continue
            # Skip steady hums if scanning manually_recorded_noises as burst
            if is_burst and "manually_recorded_noises" in str(fp).lower():
                if any(k in fp.name.lower() for k in ("air_conditioning", "fan_sound", "starbucks", "subway", "road_noise", "taxi")):
                    continue
            if not _passes_split_filter(fp, p, split):
                continue
            rel = str(fp.relative_to(p))
            dir_cands.append((_hash_key(f"{p.name}/{rel}"), fp))
        if not dir_cands:
            warnings.warn(
                f"ThreeLayerNoiseBank: 0 audio files found in {p} for split={split!r}",
                RuntimeWarning,
                stacklevel=3,
            )
            continue
        # Deterministic SHA-256 shuffle across the ENTIRE directory (eliminates alphabetical-first-200 bias!)
        dir_cands.sort(key=lambda t: t[0])
        chosen = [fp for _, fp in dir_cands[: max(1, int(max_files_per_dir))]]
        all_out.extend(chosen)
    return all_out


def _parse_musan_instrumental_map(music_files: Sequence[Path]) -> dict[Path, bool]:
    """Read MUSAN `ANNOTATIONS` files (`track_id genre Y/N artist`) to detect pure instrumental (`N`) tracks."""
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
                        # parts[2] == 'N' means NO vocals (pure instrumental -> ideal natural BGM!)
                        mp[parts[0]] = parts[2].upper() == "N"
            annot_cache[parent] = mp
        mp = annot_cache[parent]
        if fp.stem in mp:
            out[fp] = mp[fp.stem]
        else:
            # Classical / Western-Art / RFM are overwhelmingly mellow instrumental
            out[fp] = parent.name.lower() in ("hd-classical", "fma-western-art", "rfm")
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
        # Pick slightly randomized start offset in src to avoid mechanical periodic cadence
        max_shift = max(1, src.size // 4)
        shift = int(rng.integers(0, max_shift))
        nxt = np.roll(src, -shift)
        blended = out[-xf:] * fade_out + nxt[:xf] * fade_in
        out = np.concatenate([out[:-xf], blended, nxt[xf:]], axis=0)
    return np.ascontiguousarray(out[:n_samples], dtype=np.float32)


def _read_random_segment(path: Path, n_samples: int, rng: np.random.Generator, target_sr: int = 16000) -> np.ndarray:
    try:
        with sf.SoundFile(str(path)) as f:
            sr_in = int(f.samplerate)
            total_f = int(f.frames)
            if total_f <= 0 or sr_in <= 0:
                return np.zeros(n_samples, dtype=np.float32)
            need_in = max(1, int(round(n_samples * (sr_in / float(target_sr)))))
            if total_f > need_in:
                # Pick a random window; avoid extreme first/last 0.5s if file is long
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
    # Use channel 0 for multi-mic arrays (avoids phase-comb filtering from averaging 16-ch arrays!)
    mono = raw[:, 0].astype(np.float32) if raw.shape[1] > 0 else np.zeros(0, dtype=np.float32)
    if not np.all(np.isfinite(mono)):
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if sr_in != int(target_sr) and mono.size > 0:
        g = int(np.gcd(sr_in, int(target_sr)))
        mono = sig.resample_poly(mono, int(target_sr) // g, sr_in // g).astype(np.float32)
    if mono.size == 0:
        return np.zeros(n_samples, dtype=np.float32)
    mono = apply_20hz_highpass(mono, cutoff_hz=25.0, sr=target_sr)
    return _crossfade_loop_to_length(mono, n_samples, rng, sr=target_sr)


def _passes_acoustic_quality_gate(
    wav: np.ndarray,
    *,
    kind: str,  # "ambient" | "burst" | "bgm"
    sr: int = 16000,
) -> bool:
    """Fast 5-metric acoustic screen rejecting clipped, silent, spiky, harsh-HF or screeching buzz clips."""
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if x.size < 1600:
        return False
    r = float(np.sqrt(np.mean(x * x)))
    if r < 10.0 ** (-54.0 / 20.0):
        return False
    # 1. Clipping screen
    if float(np.mean(np.abs(x) >= 0.985)) > 0.003:
        return False
    # 2. Crest factor (rejects sudden explosions/pops masquerading as smooth ambient!)
    p999 = float(np.percentile(np.abs(x), 99.9))
    crest_db = 20.0 * float(np.log10(max(p999, 1e-8) / max(r, 1e-8)))
    if kind == "ambient" and crest_db > 18.0:
        return False
    if kind == "burst" and crest_db > 25.0:
        return False
    # 3. Temporal stationarity (for ambient bed: reject wildly choppy/intermittent clips)
    win = max(400, int(0.25 * sr))
    n_w = x.size // win
    if kind == "ambient" and n_w >= 4:
        blocks = x[: n_w * win].reshape(n_w, win)
        b_rms_db = 20.0 * np.log10(np.sqrt(np.mean(blocks**2, axis=1) + 1e-10))
        if float(np.std(b_rms_db)) > 6.0:
            return False
    # 4. Spectral harshness & single-frequency electronic buzz screen (fast rFFT on up to 4s)
    sub = x[: min(x.size, 4 * sr)]
    spec = np.abs(np.fft.rfft(sub * np.hanning(sub.size))) ** 2 + 1e-16
    freqs = np.fft.rfftfreq(sub.size, d=1.0 / float(sr))
    tot_e = float(np.sum(spec))
    hf_ratio = float(np.sum(spec[freqs >= 4000.0]) / tot_e)
    if kind == "ambient" and hf_ratio > 0.42:
        return False
    if kind == "burst" and hf_ratio > 0.55:
        return False
    # Reject screeching narrowband electronic tones/sirens (single 60Hz bin > 28% total energy!)
    bin_w = max(1, int(round(60.0 / max(freqs[1] if len(freqs) > 1 else 1.0, 1e-3))))
    if len(spec) > bin_w * 4:
        csum = np.concatenate([[0.0], np.cumsum(spec)])
        band_e = csum[bin_w:] - csum[:-bin_w]
        if kind != "bgm" and float(np.max(band_e) / tot_e) > 0.28:
            return False
    return True


def discover_default_natural_noise_dirs(noise_root: str | Path = "/root/group-shared/voiceprint/data/noise") -> dict[str, list[Path]]:
    """Auto-discover the cleanest real-world ambient, burst, and BGM directories under a standard noise root."""
    nr = Path(noise_root)
    amb_candidates = [
        nr / "wham-noise" / "wham_noise",
        nr / "DEMAND-noise",
        nr / "chime4noise" / "backgrounds_wav",
        nr / "QUT-noise" / "QUT-NOISE",
        nr / "rirs_noises" / "RIRS_NOISES" / "real_rirs_isotropic_noises",
        nr / "manually_recorded_noises",
        nr / "DNS5_noise_fullband_vad_filtered",
    ]
    burst_candidates = [
        nr / "manually_recorded_noises",
        nr / "rirs_noises" / "RIRS_NOISES" / "pointsource_noises",
        nr / "musan" / "musan" / "noise",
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
        burst_prob: float = 0.35,
        bgm_prob: float = 0.18,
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

        # Group by semantic category AND corpus for balanced scene-coherent sampling!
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
        # Balance across corpora via sqrt weighting so 65k DNS5 never drowns out DEMAND/WHAM/CHiME-4!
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
        if prefer_instrumental and self.music_instrumental and (not self.music_vocal or rng.random() < 0.85):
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
        max_tries: int = 8,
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
            wav = _read_random_segment(fp, n_samples, rng, target_sr=self.sr)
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
        sbr_range = scene.sbr_db_range if scene is not None else (10.0, 18.0)
        burst_pk_range = scene.burst_peak_rel_target_db if scene is not None else (-12.0, -3.0)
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
            amb_wav = apply_20hz_highpass(amb_wav, cutoff_hz=30.0, sr=self.sr)

        # Gentle room-air cohesion: blend 15-30% diffuse room tail + gentle HF air rolloff
        if rir_bundle is not None and rir_bundle.diffuse_late_rir is not None and diff_wet > 0.0:
            amb_wet = convolve_rir_same_length(amb_wav, rir_bundle.diffuse_late_rir)
            amb_wav = ((1.0 - diff_wet) * amb_wav + diff_wet * amb_wet).astype(np.float32)
        amb_wav = apply_air_absorption_shelf(
            amb_wav, rolloff_db=float(rng.uniform(*amb_hf_rng)), fc_hz=3500.0, sr=self.sr
        )
        # Organic slow fluctuation (+-1.5 dB over ~4-6s) so background breathes like real life
        amb_wav *= generate_ou_gain_envelope(rng, n_samples, sr=self.sr, std_db=1.4, tau_sec=4.8)
        desired_amb_rms = ref_r / (10.0 ** (float(snr_db) / 20.0))
        amb_bus = (amb_wav * (desired_amb_rms / max(_rms(amb_wav), 1e-6))).astype(np.float32)

        # --- Layer 2: Natural Same-Room Transient Bursts (Peak-Aware, Soft Fade, Spaced >= 2.8s!) ---
        burst_bus = np.zeros(n_samples, dtype=np.float32)
        if self.burst_files and eff_burst_p > 0.0 and rng.random() < eff_burst_p:
            n_bursts = int(rng.choice([1, 2], p=[0.65, 0.35]))
            min_gap_samps = int(2.8 * self.sr)
            placed_centers: list[int] = []
            for b_i in range(n_bursts):
                b_len = min(n_samples, int(rng.integers(int(0.65 * self.sr), max(int(0.8 * self.sr), int(2.2 * self.sr)))))
                b_wav, b_fp, _ = self._sample_clean_segment(rng, b_len, kind="burst", categories=bst_cats)
                if b_fp is None or _rms(b_wav) < 1e-6:
                    continue
                # Soft 90-140ms fade so events arrive & decay naturally inside the room
                b_wav = apply_half_hann_fade(b_wav, fade_ms=float(rng.uniform(90.0, 140.0)), sr=self.sr)
                # Route burst through SAME ROOM RIR + gentle HF rolloff so it never sounds dry/pasted!
                b_padded = np.pad(b_wav, (0, min(int(0.6 * self.sr), n_samples)), mode="constant")
                if rir_bundle is not None and rir_bundle.burst_rirs:
                    b_rir = rir_bundle.burst_rirs[b_i % len(rir_bundle.burst_rirs)]
                    b_padded = convolve_rir_same_length(b_padded, b_rir)
                b_padded = apply_air_absorption_shelf(
                    b_padded, rolloff_db=float(rng.uniform(2.0, 4.5)), fc_hz=3200.0, sr=self.sr
                )
                # Peak-Aware calibration: bound 99th-percentile peak relative to target speech RMS!
                # Completely eliminates ear-piercing 1.8x RMS transient blasts!
                pk99 = max(float(np.percentile(np.abs(b_padded), 99.0)), 1e-6)
                target_pk_db = float(rng.uniform(*burst_pk_range))
                desired_pk = (ref_r * 3.0) * (10.0 ** (target_pk_db / 20.0))
                b_scaled = (b_padded * (desired_pk / pk99)).astype(np.float32)

                # Place with >= 2.8s separation from other bursts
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

        # --- Layer 3: Same-Room Speaker-Filtered Gentle BGM (Independent SBR, Zero Dry Paste-On!) ---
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
                # 25% probability of natural mid-episode fade-in or fade-out (song starts/ends naturally)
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
