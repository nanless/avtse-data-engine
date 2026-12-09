"""Companion long-form multimodal corpus inspector & schema adapter for `/aispeech-cfs`.

Inventories and integrates natural multi-party conversational video corpora stored alongside
AVSpeech on `/aispeech-cfs/voiceprint/data/multimodal`:
  - `candor`          : Natural 30+ min dyadic conversations (authentic turn-taking & listening faces)
  - `roomreader`      : Multi-party room conversations with individual close-talk & room mics
  - `unitalk_asd`     : Multilingual in-the-wild Active Speaker Detection benchmark
  - `real_world_avse` : ISCSLP 2026 Real-World Audio-Visual Speech Enhancement benchmark
  - `audioset_strong` : Frame-level strongly labeled non-speech noise & acoustic events
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_COMPANION_CORPORA: tuple[str, ...] = (
    "candor",
    "roomreader",
    "unitalk_asd",
    "real_world_avse",
    "audioset_strong",
    "avcocktail",
    "voxceleb2_mix",
)


@dataclass
class CompanionCorpusStatus:
    slug: str
    root_path: str
    exists: bool
    receipt_type: str
    archive_files: int
    media_or_tar_samples: list[str]
    total_size_bytes: int
    role_in_avtse: str


CORPUS_ROLES: dict[str, str] = {
    "candor": "Stage-2 real 30min+ dyadic turn-taking & authentic closed-mouth listening negative spans (QS)",
    "roomreader": "Stage-2 multi-party room conversation with natural overlap (SS) & backchannel turns",
    "unitalk_asd": "Multilingual high-noise ASD calibration & off-screen competing speaker hard negatives",
    "real_world_avse": "Real-world AV-TSE / AVSE domain evaluation & visual perturbation validation",
    "audioset_strong": "Strongly-timed non-speech noise interferers for SQ/SS/QS/QQ dynamic mixing",
    "avcocktail": "Multi-speaker audio-visual cocktail-party overlap validation",
    "voxceleb2_mix": "Auxiliary multi-speaker pretraining mixtures",
}


def inspect_companion_corpora(
    multimodal_root: str | Path,
    slugs: Sequence[str] = DEFAULT_COMPANION_CORPORA,
) -> list[CompanionCorpusStatus]:
    """Audit companion corpora under `/aispeech-cfs/voiceprint/data/multimodal` without unpacking tars."""
    root = Path(multimodal_root)
    results: list[CompanionCorpusStatus] = []
    for slug in slugs:
        cdir = root / slug
        if not cdir.is_dir():
            results.append(
                CompanionCorpusStatus(
                    slug=slug,
                    root_path=str(cdir),
                    exists=False,
                    receipt_type="missing",
                    archive_files=0,
                    media_or_tar_samples=[],
                    total_size_bytes=0,
                    role_in_avtse=CORPUS_ROLES.get(slug, "Auxiliary multimodal corpus"),
                )
            )
            continue

        receipt_type = "none"
        for rname in ("archive_receipt.json", "incremental_receipt.json", "receipt.json"):
            if (cdir / rname).is_file():
                receipt_type = rname
                break

        files_found: list[Path] = []
        raw_sub = cdir / "raw"
        scan_target = raw_sub if raw_sub.is_dir() else cdir
        for entry in sorted(scan_target.iterdir()):
            if entry.is_file():
                files_found.append(entry)
            elif entry.is_dir():
                for sub_e in sorted(entry.iterdir())[:10]:
                    if sub_e.is_file():
                        files_found.append(sub_e)

        total_bytes = sum(f.stat().st_size for f in files_found if f.exists())
        samples = [str(f.relative_to(cdir)) for f in files_found[:5]]
        results.append(
            CompanionCorpusStatus(
                slug=slug,
                root_path=str(cdir),
                exists=True,
                receipt_type=receipt_type,
                archive_files=len(files_found),
                media_or_tar_samples=samples,
                total_size_bytes=int(total_bytes),
                role_in_avtse=CORPUS_ROLES.get(slug, "Auxiliary multimodal corpus"),
            )
        )
    return results


def export_companion_inventory_json(
    multimodal_root: str | Path,
    out_json: str | Path,
    slugs: Sequence[str] = DEFAULT_COMPANION_CORPORA,
) -> list[dict]:
    records = [asdict(s) for s in inspect_companion_corpora(multimodal_root, slugs=slugs)]
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return records
