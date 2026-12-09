"""Audio signal processing, production ONNX model wrappers, and phase-preserving purification."""

from avtse_curator.audio.dsp import (
    apply_20hz_highpass,
    apply_half_hann_fade,
    compute_clipping_ratio,
    estimate_bgm_accompaniment_enr_db,
    estimate_effective_bandwidth_hz,
)
from avtse_curator.audio.mask_purifier import purify_phase_preserving_wiener
from avtse_curator.audio.onnx_models import (
    BrouhahaAcousticsONNX,
    DNSMOSP835Scorer,
    DNSMOSScores,
    Nemotron3Diarizer25Hz,
    ReDimNet2PlusSV,
    l2_normalize,
)

__all__ = [
    "BrouhahaAcousticsONNX",
    "DNSMOSP835Scorer",
    "DNSMOSScores",
    "Nemotron3Diarizer25Hz",
    "ReDimNet2PlusSV",
    "apply_20hz_highpass",
    "apply_half_hann_fade",
    "compute_clipping_ratio",
    "estimate_bgm_accompaniment_enr_db",
    "estimate_effective_bandwidth_hz",
    "l2_normalize",
    "purify_phase_preserving_wiener",
]
