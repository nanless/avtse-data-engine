"""Physically Coherent Joint Acoustic Scene Profiles & Spatial Audio Filters.

Replaces independent uniform random sampling of RT60, interferer count, SIR, SNR, bursts, and BGM
with unified real-world acoustic scenes (quiet study, home living, open office, cafe/bistro,
street/transit, reverberant hall, near-field studio) so every generated episode sounds like one
authentic recording inside a real physical space.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.signal as sig


@dataclass(frozen=True)
class AcousticSceneProfile:
    scene_id: str
    zh_name: str
    weight: float
    rt60_range_s: tuple[float, float]
    allow_dry_rir: bool
    target_dist_range_m: tuple[float, float]
    interf_dist_range_m: tuple[float, float]
    interferer_count_probs: tuple[float, float, float, float]
    sir_db_range: tuple[float, float]
    snr_db_range: tuple[float, float]
    ambient_categories: tuple[str, ...]
    burst_prob: float
    burst_categories: tuple[str, ...]
    burst_peak_rel_target_db: tuple[float, float]
    bgm_prob: float
    bgm_mode: str  # "none" | "in_room_speaker" | "ceiling_pa" | "distant_bleed"
    sbr_db_range: tuple[float, float]
    interf_hf_rolloff_db: tuple[float, float]
    ambient_hf_rolloff_db: tuple[float, float]
    diffuse_ambient_wet: float


ACOUSTIC_SCENES: dict[str, AcousticSceneProfile] = {
    "quiet_study": AcousticSceneProfile(
        scene_id="quiet_study",
        zh_name="安静书房 / 居家办公",
        weight=0.20,
        rt60_range_s=(0.16, 0.34),
        allow_dry_rir=True,
        target_dist_range_m=(0.45, 0.95),
        interf_dist_range_m=(1.8, 4.2),
        interferer_count_probs=(0.15, 0.65, 0.20, 0.0),
        sir_db_range=(0.0, 10.0),
        snr_db_range=(14.0, 24.0),
        ambient_categories=("room_tone", "office", "home"),
        burst_prob=0.28,
        burst_categories=("burst_office", "burst_home"),
        burst_peak_rel_target_db=(-14.0, -5.0),
        bgm_prob=0.06,
        bgm_mode="in_room_speaker",
        sbr_db_range=(14.0, 22.0),
        interf_hf_rolloff_db=(2.0, 4.5),
        ambient_hf_rolloff_db=(2.0, 4.5),
        diffuse_ambient_wet=0.20,
    ),
    "home_living": AcousticSceneProfile(
        scene_id="home_living",
        zh_name="家庭客厅 / 日常居家",
        weight=0.22,
        rt60_range_s=(0.24, 0.48),
        allow_dry_rir=False,
        target_dist_range_m=(0.65, 1.35),
        interf_dist_range_m=(1.5, 4.2),
        interferer_count_probs=(0.05, 0.60, 0.30, 0.05),
        sir_db_range=(-3.0, 8.0),
        snr_db_range=(8.0, 18.0),
        ambient_categories=("home", "room_tone"),
        burst_prob=0.35,
        burst_categories=("burst_home", "burst_office"),
        burst_peak_rel_target_db=(-12.0, -3.0),
        bgm_prob=0.22,
        bgm_mode="in_room_speaker",
        sbr_db_range=(10.0, 18.0),
        interf_hf_rolloff_db=(1.8, 4.0),
        ambient_hf_rolloff_db=(2.0, 4.5),
        diffuse_ambient_wet=0.25,
    ),
    "open_office": AcousticSceneProfile(
        scene_id="open_office",
        zh_name="开放办公室 / 会议室",
        weight=0.20,
        rt60_range_s=(0.28, 0.56),
        allow_dry_rir=False,
        target_dist_range_m=(0.55, 1.20),
        interf_dist_range_m=(1.5, 5.0),
        interferer_count_probs=(0.0, 0.50, 0.35, 0.15),
        sir_db_range=(-5.0, 6.0),
        snr_db_range=(8.0, 17.0),
        ambient_categories=("office", "room_tone"),
        burst_prob=0.40,
        burst_categories=("burst_office",),
        burst_peak_rel_target_db=(-12.0, -4.0),
        bgm_prob=0.04,
        bgm_mode="in_room_speaker",
        sbr_db_range=(14.0, 20.0),
        interf_hf_rolloff_db=(2.0, 5.0),
        ambient_hf_rolloff_db=(2.0, 4.5),
        diffuse_ambient_wet=0.25,
    ),
    "cafe_bistro": AcousticSceneProfile(
        scene_id="cafe_bistro",
        zh_name="咖啡馆 / 餐厅交谈",
        weight=0.16,
        rt60_range_s=(0.36, 0.68),
        allow_dry_rir=False,
        target_dist_range_m=(0.50, 1.10),
        interf_dist_range_m=(1.3, 4.5),
        interferer_count_probs=(0.0, 0.30, 0.45, 0.25),
        sir_db_range=(-8.0, 4.0),
        snr_db_range=(2.0, 12.0),
        ambient_categories=("cafe", "home"),
        burst_prob=0.35,
        burst_categories=("burst_home", "burst_office"),
        burst_peak_rel_target_db=(-10.0, -2.0),
        bgm_prob=0.45,
        bgm_mode="ceiling_pa",
        sbr_db_range=(8.0, 16.0),
        interf_hf_rolloff_db=(2.0, 4.5),
        ambient_hf_rolloff_db=(1.5, 3.5),
        diffuse_ambient_wet=0.30,
    ),
    "street_transit": AcousticSceneProfile(
        scene_id="street_transit",
        zh_name="户外街道 / 通勤交通",
        weight=0.08,
        rt60_range_s=(0.08, 0.24),
        allow_dry_rir=True,
        target_dist_range_m=(0.35, 0.85),
        interf_dist_range_m=(1.2, 4.0),
        interferer_count_probs=(0.05, 0.50, 0.30, 0.15),
        sir_db_range=(-7.0, 5.0),
        snr_db_range=(0.0, 10.0),
        ambient_categories=("street", "cafe"),
        burst_prob=0.30,
        burst_categories=("burst_street", "burst_home"),
        burst_peak_rel_target_db=(-10.0, -2.0),
        bgm_prob=0.10,
        bgm_mode="distant_bleed",
        sbr_db_range=(12.0, 20.0),
        interf_hf_rolloff_db=(2.5, 5.5),
        ambient_hf_rolloff_db=(1.5, 4.0),
        diffuse_ambient_wet=0.12,
    ),
    "reverb_hall": AcousticSceneProfile(
        scene_id="reverb_hall",
        zh_name="大教室 / 礼堂强混响",
        weight=0.08,
        rt60_range_s=(0.48, 0.85),
        allow_dry_rir=False,
        target_dist_range_m=(0.80, 1.80),
        interf_dist_range_m=(2.0, 6.0),
        interferer_count_probs=(0.0, 0.60, 0.30, 0.10),
        sir_db_range=(-5.0, 5.0),
        snr_db_range=(6.0, 16.0),
        ambient_categories=("room_tone", "office"),
        burst_prob=0.22,
        burst_categories=("burst_office",),
        burst_peak_rel_target_db=(-12.0, -4.0),
        bgm_prob=0.06,
        bgm_mode="ceiling_pa",
        sbr_db_range=(12.0, 20.0),
        interf_hf_rolloff_db=(2.5, 5.5),
        ambient_hf_rolloff_db=(2.5, 5.0),
        diffuse_ambient_wet=0.35,
    ),
    "nearfield_dry": AcousticSceneProfile(
        scene_id="nearfield_dry",
        zh_name="近讲耳机 / 播客连麦",
        weight=0.06,
        rt60_range_s=(0.12, 0.24),
        allow_dry_rir=True,
        target_dist_range_m=(0.25, 0.60),
        interf_dist_range_m=(1.4, 3.8),
        interferer_count_probs=(0.10, 0.65, 0.20, 0.05),
        sir_db_range=(-2.0, 10.0),
        snr_db_range=(14.0, 24.0),
        ambient_categories=("room_tone", "office"),
        burst_prob=0.20,
        burst_categories=("burst_office",),
        burst_peak_rel_target_db=(-16.0, -7.0),
        bgm_prob=0.10,
        bgm_mode="in_room_speaker",
        sbr_db_range=(14.0, 22.0),
        interf_hf_rolloff_db=(1.5, 3.5),
        ambient_hf_rolloff_db=(2.0, 4.0),
        diffuse_ambient_wet=0.10,
    ),
}


def sample_acoustic_scene(
    rng: np.random.Generator,
    *,
    allowed_scenes: Sequence[str] | None = None,
) -> AcousticSceneProfile:
    """Sample a physically coherent `AcousticSceneProfile` weighted by realistic occurrence frequency."""
    keys = [k for k in (allowed_scenes or list(ACOUSTIC_SCENES.keys())) if k in ACOUSTIC_SCENES]
    if not keys:
        keys = list(ACOUSTIC_SCENES.keys())
    weights = np.array([ACOUSTIC_SCENES[k].weight for k in keys], dtype=np.float64)
    weights /= max(float(np.sum(weights)), 1e-8)
    chosen = keys[int(rng.choice(len(keys), p=weights))]
    return ACOUSTIC_SCENES[chosen]


def apply_air_absorption_shelf(
    wav: np.ndarray,
    *,
    rolloff_db: float = 3.0,
    fc_hz: float = 3000.0,
    sr: int = 16000,
) -> np.ndarray:
    """Apply a smooth high-frequency shelf attenuation simulating off-axis directivity & air absorption."""
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if x.size < 32 or abs(float(rolloff_db)) < 0.2:
        return np.ascontiguousarray(x, dtype=np.float32)
    nyq = 0.5 * float(sr)
    fc = float(np.clip(fc_hz, 500.0, 0.85 * nyq))
    # First-order high-shelf via lowpass/highpass blend: y = x_lp + g_hi * x_hp
    g_hi = 10.0 ** (-abs(float(rolloff_db)) / 20.0)
    b_lp, a_lp = sig.butter(1, fc / nyq, btype="low")
    x_lp = sig.lfilter(b_lp, a_lp, x)
    x_hp = x - x_lp
    return np.ascontiguousarray(x_lp + g_hi * x_hp, dtype=np.float32)


def apply_room_speaker_bandpass(
    wav: np.ndarray,
    *,
    mode: str = "in_room_speaker",
    sr: int = 16000,
) -> np.ndarray:
    """Shape raw music/BGM to sound like a real in-room TV, cafe ceiling speaker, or distant wall bleed."""
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if x.size < 64:
        return np.ascontiguousarray(x, dtype=np.float32)
    nyq = 0.5 * float(sr)
    if mode == "distant_bleed":
        sos = sig.butter(2, [140.0 / nyq, min(2200.0 / nyq, 0.90)], btype="bandpass", output="sos")
    elif mode == "ceiling_pa":
        sos = sig.butter(2, [160.0 / nyq, min(5500.0 / nyq, 0.92)], btype="bandpass", output="sos")
    else:  # in_room_speaker (TV / bookshelf / laptop speaker)
        sos = sig.butter(2, [110.0 / nyq, min(6800.0 / nyq, 0.94)], btype="bandpass", output="sos")
    return np.ascontiguousarray(sig.sosfilt(sos, x), dtype=np.float32)


def generate_ou_gain_envelope(
    rng: np.random.Generator,
    n_samples: int,
    *,
    sr: int = 16000,
    std_db: float = 1.6,
    tau_sec: float = 4.5,
) -> np.ndarray:
    """Generate a smooth organic Ornstein-Uhlenbeck gain contour (linear amplitude multiplier) for natural dynamics."""
    if n_samples <= 0 or std_db <= 0.0:
        return np.ones(max(0, n_samples), dtype=np.float32)
    step = max(1, int(round(0.04 * sr)))  # 25Hz control rate -> zero overhead
    n_ctrl = max(2, int(np.ceil(n_samples / float(step))) + 1)
    dt = step / float(sr)
    phi = float(np.exp(-dt / max(tau_sec, 0.5)))
    innov_std = float(std_db) * float(np.sqrt(max(1e-6, 1.0 - phi * phi)))
    z = np.zeros(n_ctrl, dtype=np.float64)
    z[0] = float(rng.normal(0.0, 0.5 * std_db))
    eps = rng.normal(0.0, innov_std, size=n_ctrl)
    for i in range(1, n_ctrl):
        z[i] = phi * z[i - 1] + eps[i]
    z = np.clip(z, -2.2 * std_db, 2.2 * std_db)
    t_ctrl = np.linspace(0.0, 1.0, n_ctrl, dtype=np.float64)
    t_full = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    db_full = np.interp(t_full, t_ctrl, z)
    return (10.0 ** (db_full / 20.0)).astype(np.float32)
