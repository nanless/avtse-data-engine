"""I/O utilities & multi-corpus adapters (`AVSpeech`, `VoxCeleb2`, `LRS3`, `CANDOR`, `RoomReader`, `JSONL`)."""

from avtse_curator.io.avspeech_meta import AVSpeechAnnotation, AVSpeechMetadataIndex
from avtse_curator.io.companion_corpora import CompanionCorpusStatus, inspect_companion_corpora
from avtse_curator.io.corpus_adapters import (
    AVSpeechConformedAdapter,
    BaseCorpusAdapter,
    CorpusItemSpec,
    DirectoryVideoCorpusAdapter,
    JSONLManifestCorpusAdapter,
    LongFormDialogCorpusAdapter,
    detect_hard_shot_cuts,
    extract_embedded_audio_to_wav,
)
from avtse_curator.io.dialog_corpora import CANDORZipDialogAdapter, RoomReaderDialogAdapter
from avtse_curator.io.tos_conformed import (
    ConformedColdSnapshot,
    DecodedAVClip,
    decode_local_pair_25fps_16k,
    decode_pair_bytes_25fps_16k,
    parse_clip_stem,
)

__all__ = [
    "AVSpeechAnnotation",
    "AVSpeechConformedAdapter",
    "AVSpeechMetadataIndex",
    "BaseCorpusAdapter",
    "CANDORZipDialogAdapter",
    "CompanionCorpusStatus",
    "ConformedColdSnapshot",
    "CorpusItemSpec",
    "DecodedAVClip",
    "DirectoryVideoCorpusAdapter",
    "JSONLManifestCorpusAdapter",
    "LongFormDialogCorpusAdapter",
    "RoomReaderDialogAdapter",
    "decode_local_pair_25fps_16k",
    "decode_pair_bytes_25fps_16k",
    "detect_hard_shot_cuts",
    "extract_embedded_audio_to_wav",
    "inspect_companion_corpora",
    "parse_clip_stem",
]
