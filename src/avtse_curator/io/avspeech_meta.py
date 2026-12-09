"""Official AVSpeech CSV metadata indexer & same-`youtube_id` multi-clip grouper.

Parses `avspeech_train.csv` and `avspeech_test.csv` (`youtube_id, start_sec, end_sec, face_x, face_y`)
to recover the target speaker's normalized first-frame coordinate `(face_x, face_y)` that standard
AVSR pipelines (`auto_avsr` / `av_hubert`) discard, and clusters adjacent clips sharing the same
parent `youtube_id` for 15s–60s long-form sequence assembly.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class AVSpeechAnnotation:
    youtube_id: str
    start_sec: float
    end_sec: float
    face_x: float
    face_y: float
    split: str = "train"

    @property
    def clip_stem(self) -> str:
        return f"{self.youtube_id}_{self.start_sec:.6f}-{self.end_sec:.6f}"

    @property
    def duration_s(self) -> float:
        return round(self.end_sec - self.start_sec, 6)


class AVSpeechMetadataIndex:
    """Fast lookup of `(face_x, face_y)` target anchors & same-`youtube_id` temporal siblings."""

    def __init__(self, records: Sequence[AVSpeechAnnotation] = ()) -> None:
        self.by_stem: dict[str, AVSpeechAnnotation] = {}
        self.by_ytid: dict[str, list[AVSpeechAnnotation]] = defaultdict(list)
        for rec in records:
            self.add(rec)

    def add(self, rec: AVSpeechAnnotation) -> None:
        self.by_stem[rec.clip_stem] = rec
        self.by_ytid[rec.youtube_id].append(rec)

    def finalize_sort(self) -> None:
        for ytid in self.by_ytid:
            self.by_ytid[ytid].sort(key=lambda r: (r.start_sec, r.end_sec))

    @classmethod
    def from_csv_files(
        cls,
        annotations_dir: str | Path,
        *,
        target_stems: set[str] | None = None,
        splits: Iterable[str] = ("train", "test"),
    ) -> "AVSpeechMetadataIndex":
        """Load official `avspeech_{split}.csv`, optionally filtering to `target_stems` for low RAM."""
        ann_dir = Path(annotations_dir)
        idx = cls()
        # Also allow fuzzy start_sec matching within 5ms if float formatting differs slightly
        target_ytids: set[str] | None = None
        if target_stems is not None:
            target_ytids = {s[:11] for s in target_stems if len(s) >= 12}

        for sp in splits:
            csv_p = ann_dir / f"avspeech_{sp}.csv"
            if not csv_p.is_file():
                continue
            with csv_p.open("r", encoding="utf-8") as fp:
                reader = csv.reader(fp)
                for row in reader:
                    if len(row) < 5:
                        continue
                    ytid = row[0].strip()
                    if target_ytids is not None and ytid not in target_ytids:
                        continue
                    try:
                        st = float(row[1])
                        ed = float(row[2])
                        fx = float(row[3])
                        fy = float(row[4])
                    except ValueError:
                        continue
                    rec = AVSpeechAnnotation(
                        youtube_id=ytid,
                        start_sec=st,
                        end_sec=ed,
                        face_x=fx,
                        face_y=fy,
                        split=sp,
                    )
                    if target_stems is None or rec.clip_stem in target_stems:
                        idx.add(rec)
                    elif target_ytids is not None and ytid in target_ytids:
                        # Keep same-video siblings so we know temporal context & fuzzy matches
                        idx.add(rec)
        idx.finalize_sort()
        return idx

    def lookup(self, clip_key_or_stem: str, tol_sec: float = 0.02) -> AVSpeechAnnotation | None:
        """Exact stem lookup with 20ms tolerance fallback on `(youtube_id, start_sec)`."""
        stem = clip_key_or_stem.split("/")[-1]
        if stem.endswith((".mp4", ".wav")):
            stem = stem[:-4]
        if stem in self.by_stem:
            return self.by_stem[stem]
        if len(stem) > 12 and stem[11] == "_":
            ytid = stem[:11]
            try:
                s_str, _ = stem[12:].split("-", 1)
                st = float(s_str)
            except ValueError:
                return None
            candidates = self.by_ytid.get(ytid, ())
            best = min(candidates, key=lambda r: abs(r.start_sec - st), default=None)
            if best is not None and abs(best.start_sec - st) <= tol_sec:
                return best
        return None

    def multi_clip_youtube_groups(self, min_clips: int = 2) -> dict[str, list[AVSpeechAnnotation]]:
        """Return parent `youtube_id`s containing `>= min_clips` segments sorted chronologically."""
        return {
            ytid: list(recs)
            for ytid, recs in self.by_ytid.items()
            if len(recs) >= int(min_clips)
        }
