"""Long-form (`15s–60s`) 4-state (`SS/SQ/QS/QQ`) dynamic mixing, RIR acoustics & visual perturbations."""

from avtse_curator.dataset.longform_mixer import (
    REGIME_QQ,
    REGIME_QS,
    REGIME_SQ,
    REGIME_SS,
    CleanSpeechClipItem,
    LongFormAVTSEDataset,
    collate_avtse_batch,
    load_curated_asset_bundle,
    load_curated_asset_pool,
)
from avtse_curator.dataset.noise_bank import ThreeLayerNoiseBank
from avtse_curator.dataset.rir_acoustics import (
    RoomRIRBundle,
    convolve_rir_same_length,
    estimate_rt60_from_c50_db,
    sample_shared_room_rirs,
)
from avtse_curator.dataset.rir_bank import HybridRIRBank, RealMeasuredRIRBank
from avtse_curator.dataset.visual_augment import (
    OCCLUSION_BLACKOUT,
    OCCLUSION_FREEZE,
    OCCLUSION_SOURCE_DROPOUT,
    OCCLUSION_SOURCE_NONE,
    OCCLUSION_SOURCE_REAL,
    OCCLUSION_SOURCE_SYNTHETIC,
    apply_global_av_micro_jitter,
    apply_natural_lip_occlusion_or_dropout,
    apply_piecewise_freeze_and_catchup,
    apply_piecewise_freeze_with_mask,
    apply_post_lock_occlusion_event,
    compute_occlusion_elapsed_sec_25hz,
    palindrome_loop_frames,
    shift_1d_edge,
)
from avtse_curator.dataset.visual_degradation import (
    AlphaMattingOccluderBank,
    apply_compound_video_degradation,
)

__all__ = [
    "AlphaMattingOccluderBank",
    "CleanSpeechClipItem",
    "HybridRIRBank",
    "LongFormAVTSEDataset",
    "OCCLUSION_BLACKOUT",
    "OCCLUSION_FREEZE",
    "OCCLUSION_SOURCE_DROPOUT",
    "OCCLUSION_SOURCE_NONE",
    "OCCLUSION_SOURCE_REAL",
    "OCCLUSION_SOURCE_SYNTHETIC",
    "REGIME_QQ",
    "REGIME_QS",
    "REGIME_SQ",
    "REGIME_SS",
    "RealMeasuredRIRBank",
    "RoomRIRBundle",
    "ThreeLayerNoiseBank",
    "apply_compound_video_degradation",
    "apply_global_av_micro_jitter",
    "apply_natural_lip_occlusion_or_dropout",
    "apply_piecewise_freeze_and_catchup",
    "apply_piecewise_freeze_with_mask",
    "apply_post_lock_occlusion_event",
    "collate_avtse_batch",
    "compute_occlusion_elapsed_sec_25hz",
    "convolve_rir_same_length",
    "estimate_rt60_from_c50_db",
    "load_curated_asset_bundle",
    "load_curated_asset_pool",
    "palindrome_loop_frames",
    "sample_shared_room_rirs",
    "shift_1d_edge",
]
