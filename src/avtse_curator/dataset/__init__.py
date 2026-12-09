"""Long-form (`15s–60s`) 4-state (`SS/SQ/QS/QQ`) dynamic mixing, RIR acoustics & visual perturbations."""

from avtse_curator.dataset.longform_mixer import (
    REGIME_QQ,
    REGIME_QS,
    REGIME_SQ,
    REGIME_SS,
    CleanSpeechClipItem,
    LongFormAVTSEDataset,
    collate_avtse_batch,
)
from avtse_curator.dataset.rir_acoustics import (
    RoomRIRBundle,
    convolve_rir_same_length,
    sample_shared_room_rirs,
)
from avtse_curator.dataset.visual_augment import (
    apply_global_av_micro_jitter,
    apply_natural_lip_occlusion_or_dropout,
    apply_piecewise_freeze_and_catchup,
    palindrome_loop_frames,
)

__all__ = [
    "CleanSpeechClipItem",
    "LongFormAVTSEDataset",
    "REGIME_QQ",
    "REGIME_QS",
    "REGIME_SQ",
    "REGIME_SS",
    "RoomRIRBundle",
    "apply_global_av_micro_jitter",
    "apply_natural_lip_occlusion_or_dropout",
    "apply_piecewise_freeze_and_catchup",
    "collate_avtse_batch",
    "convolve_rir_same_length",
    "palindrome_loop_frames",
    "sample_shared_room_rirs",
]
