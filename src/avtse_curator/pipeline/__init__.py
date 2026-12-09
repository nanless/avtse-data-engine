"""Offline curation pipeline: Tri-Modal 25Hz FSM, 5-Stage Clean Gates, and Multi-Corpus Worker."""

from avtse_curator.pipeline.curator_worker import (
    AVSpeechCuratorEngine,
    MultiCorpusAVTSECurator,
    build_corpus_adapter,
    run_adapter_curation,
    run_volume_curation,
)
from avtse_curator.pipeline.quality_gates import (
    CleanTargetAdmissionDecision,
    evaluate_five_stage_clean_gates,
)
from avtse_curator.pipeline.state_machine import (
    STATE_A_CLEAN,
    STATE_A_OVERLAP,
    STATE_B_HARD_MOTION,
    STATE_B_HARD_STILL,
    STATE_B_STATIC,
    STATE_C_OCCLUDED,
    STATE_D_ABSENT,
    STATE_NAMES,
    STATE_QUARANTINE,
    FrameSpan,
    TriModalArbitrationResult,
    run_trimodal_25hz_fsm,
)

__all__ = [
    "AVSpeechCuratorEngine",
    "CleanTargetAdmissionDecision",
    "FrameSpan",
    "MultiCorpusAVTSECurator",
    "STATE_A_CLEAN",
    "STATE_A_OVERLAP",
    "STATE_B_HARD_MOTION",
    "STATE_B_HARD_STILL",
    "STATE_B_STATIC",
    "STATE_C_OCCLUDED",
    "STATE_D_ABSENT",
    "STATE_NAMES",
    "STATE_QUARANTINE",
    "TriModalArbitrationResult",
    "build_corpus_adapter",
    "evaluate_five_stage_clean_gates",
    "run_adapter_curation",
    "run_trimodal_25hz_fsm",
    "run_volume_curation",
]
