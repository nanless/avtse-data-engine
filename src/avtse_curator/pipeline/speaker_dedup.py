"""Stage-1.5 Global Bimodal Speaker Clustering & Zero-Leakage Train/Eval Quarantine.

Prevents hidden cross-video and cross-corpus speaker leakage (e.g. same YouTube creator across
AVSpeech train/test, VoxCeleb2, LRS3, or same tutor across CANDOR/RoomReader sessions) by building
a global speaker graph combining:
  1. Exact source video ID (`youtube_id`) & native speaker ID links;
  2. Bimodal audio voiceprint (`192-D ReDimNet2`) + visual face (`512-D ArcFace`) cosine graph;
  3. Test-First Quarantine: any training clip hitting an eval cluster, eval `youtube_id`, or
     cross-split near-neighbor threshold is removed from `train` and logged for audit!
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class SpeakerIdentityRecord:
    clip_id: str
    corpus: str
    split: str  # "train" | "val" | "test"
    group_id: str
    youtube_id: str | None = None
    native_speaker_id: str | None = None
    voiceprint_192d: np.ndarray | None = None
    face_emb_512d: np.ndarray | None = None


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _normalize_matrix(vecs: Sequence[np.ndarray | None], dim: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(vecs)
    mat = np.zeros((n, dim), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    for i, v in enumerate(vecs):
        if v is None:
            continue
        arr = np.asarray(v, dtype=np.float32).reshape(-1)
        if arr.size != dim or not np.all(np.isfinite(arr)):
            continue
        nrm = float(np.linalg.norm(arr))
        if nrm > 1e-6:
            mat[i] = arr / nrm
            valid[i] = True
    return mat, valid


def _cosine_edges_blocked(
    sv_mat: np.ndarray,
    sv_valid: np.ndarray,
    face_mat: np.ndarray,
    face_valid: np.ndarray,
    *,
    bimodal_sv_thresh: float = 0.62,
    bimodal_face_thresh: float = 0.55,
    strong_face_thresh: float = 0.72,
    strong_sv_thresh: float = 0.78,
    block_size: int = 1024,
) -> list[tuple[int, int]]:
    """Compute exact bimodal similarity edges via GPU/CPU blocked matrix multiplication."""
    n = sv_mat.shape[0]
    if n <= 1:
        return []
    device = torch.device("cuda" if (torch.cuda.is_available() and n >= 512) else "cpu")
    sv_t = torch.from_numpy(sv_mat).to(device)
    sv_v = torch.from_numpy(sv_valid).to(device)
    fc_t = torch.from_numpy(face_mat).to(device)
    fc_v = torch.from_numpy(face_valid).to(device)

    edges: list[tuple[int, int]] = []
    for i0 in range(0, n, block_size):
        i1 = min(n, i0 + block_size)
        for j0 in range(i0, n, block_size):
            j1 = min(n, j0 + block_size)
            sv_sim = sv_t[i0:i1] @ sv_t[j0:j1].T
            fc_sim = fc_t[i0:i1] @ fc_t[j0:j1].T
            both_sv = sv_v[i0:i1].unsqueeze(1) & sv_v[j0:j1].unsqueeze(0)
            both_fc = fc_v[i0:i1].unsqueeze(1) & fc_v[j0:j1].unsqueeze(0)

            hit_bi = both_sv & both_fc & (sv_sim >= bimodal_sv_thresh) & (fc_sim >= bimodal_face_thresh)
            hit_fc = both_fc & (fc_sim >= strong_face_thresh)
            hit_sv = both_sv & (sv_sim >= strong_sv_thresh)
            hits = hit_bi | hit_fc | hit_sv
            if i0 == j0:
                hits = torch.triu(hits, diagonal=1)
            nz = torch.nonzero(hits, as_tuple=False).cpu().numpy()
            for r, c in nz:
                edges.append((i0 + int(r), j0 + int(c)))
    return edges


def cluster_and_quarantine_speaker_leakage(
    records: Sequence[SpeakerIdentityRecord],
    *,
    bimodal_sv_thresh: float = 0.62,
    bimodal_face_thresh: float = 0.55,
    strong_face_thresh: float = 0.72,
    strong_sv_thresh: float = 0.78,
    cross_split_sv_guard: float = 0.68,
    cross_split_face_guard: float = 0.65,
) -> dict[str, Any]:
    """Assign `global_speaker_cluster_id` to all records and quarantine any train<->eval speaker leakage."""
    n = len(records)
    if n == 0:
        return {
            "total_records": 0,
            "num_clusters": 0,
            "cluster_ids": {},
            "quarantined_train_ids": [],
            "quarantine_reasons": {},
            "clean_train_ids": [],
            "eval_ids": [],
            "train_eval_cluster_overlap": 0,
        }

    uf = _UnionFind(n)

    # Layer 1: Exact youtube_id & native_speaker_id links
    by_yt: dict[str, list[int]] = defaultdict(list)
    by_spk: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        if rec.youtube_id:
            by_yt[rec.youtube_id].append(idx)
        if rec.native_speaker_id:
            by_spk[f"{rec.corpus}:{rec.native_speaker_id}"].append(idx)
    for idxs in (*by_yt.values(), *by_spk.values()):
        for k in range(1, len(idxs)):
            uf.union(idxs[0], idxs[k])

    # Layer 2: Bimodal voiceprint + face similarity graph
    sv_mat, sv_valid = _normalize_matrix([r.voiceprint_192d for r in records], 192)
    fc_mat, fc_valid = _normalize_matrix([r.face_emb_512d for r in records], 512)
    for a, b in _cosine_edges_blocked(
        sv_mat,
        sv_valid,
        fc_mat,
        fc_valid,
        bimodal_sv_thresh=bimodal_sv_thresh,
        bimodal_face_thresh=bimodal_face_thresh,
        strong_face_thresh=strong_face_thresh,
        strong_sv_thresh=strong_sv_thresh,
    ):
        uf.union(a, b)

    root_to_cid: dict[int, str] = {}
    rec_cids: list[str] = []
    for i in range(n):
        r = uf.find(i)
        if r not in root_to_cid:
            root_to_cid[r] = f"gspk_{len(root_to_cid):06d}"
        rec_cids.append(root_to_cid[r])

    # Layer 3: Test-First Quarantine (reserve all val/test clusters & youtube_ids; check near-neighbors!)
    eval_indices = [i for i, r in enumerate(records) if r.split in ("val", "test")]
    train_indices = [i for i, r in enumerate(records) if r.split == "train"]
    eval_clusters = {rec_cids[i] for i in eval_indices}
    eval_ytids = {records[i].youtube_id for i in eval_indices if records[i].youtube_id}

    quarantined_train: set[int] = set()
    reasons: dict[str, str] = {}
    for ti in train_indices:
        if rec_cids[ti] in eval_clusters:
            quarantined_train.add(ti)
            reasons[records[ti].clip_id] = f"cluster_collision:{rec_cids[ti]}"
        elif records[ti].youtube_id and records[ti].youtube_id in eval_ytids:
            quarantined_train.add(ti)
            reasons[records[ti].clip_id] = f"youtube_id_collision:{records[ti].youtube_id}"

    # Cross-split near-neighbor safety margin check (blocked matmul + transitive cluster quarantine)
    if eval_indices and train_indices:
        tr_rem = [i for i in train_indices if i not in quarantined_train]
        if tr_rem:
            ev_sv_v = sv_valid[eval_indices]
            ev_fc_v = fc_valid[eval_indices]
            ev_sv_valid = sv_mat[eval_indices][ev_sv_v] if np.any(ev_sv_v) else np.zeros((0, 192), dtype=np.float32)
            ev_fc_valid = fc_mat[eval_indices][ev_fc_v] if np.any(ev_fc_v) else np.zeros((0, 512), dtype=np.float32)
            near_hit_clusters: set[str] = set()
            blk = 1024
            for b0 in range(0, len(tr_rem), blk):
                sub_idx = tr_rem[b0 : b0 + blk]
                sub_arr = np.asarray(sub_idx, dtype=np.int64)
                if ev_sv_valid.shape[0] > 0:
                    sims_sv = sv_mat[sub_arr] @ ev_sv_valid.T
                    max_sv_arr = np.max(sims_sv, axis=1)
                else:
                    max_sv_arr = np.full(len(sub_idx), -1.0, dtype=np.float32)
                if ev_fc_valid.shape[0] > 0:
                    sims_fc = fc_mat[sub_arr] @ ev_fc_valid.T
                    max_fc_arr = np.max(sims_fc, axis=1)
                else:
                    max_fc_arr = np.full(len(sub_idx), -1.0, dtype=np.float32)
                for loc_i, ti in enumerate(sub_idx):
                    if sv_valid[ti] and float(max_sv_arr[loc_i]) >= cross_split_sv_guard:
                        quarantined_train.add(ti)
                        reasons[records[ti].clip_id] = f"near_neighbor_sv:{float(max_sv_arr[loc_i]):.3f}"
                        near_hit_clusters.add(rec_cids[ti])
                    elif fc_valid[ti] and float(max_fc_arr[loc_i]) >= cross_split_face_guard:
                        quarantined_train.add(ti)
                        reasons[records[ti].clip_id] = f"near_neighbor_face:{float(max_fc_arr[loc_i]):.3f}"
                        near_hit_clusters.add(rec_cids[ti])
            # Transitively quarantine all sibling train clips belonging to any near-neighbor hit cluster!
            if near_hit_clusters:
                for ti in train_indices:
                    if ti not in quarantined_train and rec_cids[ti] in near_hit_clusters:
                        quarantined_train.add(ti)
                        reasons[records[ti].clip_id] = f"transitive_near_neighbor_cluster:{rec_cids[ti]}"

    clean_train = [i for i in train_indices if i not in quarantined_train]
    clean_train_clusters = {rec_cids[i] for i in clean_train}
    return {
        "total_records": n,
        "num_clusters": len(root_to_cid),
        "cluster_ids": {records[i].clip_id: rec_cids[i] for i in range(n)},
        "quarantined_train_ids": sorted(records[i].clip_id for i in quarantined_train),
        "quarantine_reasons": reasons,
        "clean_train_ids": sorted(records[i].clip_id for i in clean_train),
        "eval_ids": sorted(records[i].clip_id for i in eval_indices),
        "train_eval_cluster_overlap": len(clean_train_clusters & eval_clusters),
    }


def load_identity_records_from_assets(
    assets_dir: str | Path,
    *,
    corpus: str = "avspeech",
    split: str = "train",
) -> list[SpeakerIdentityRecord]:
    """Read `voiceprint` (192-D) and `face_prototype` (512-D) from curated `.npz` assets."""
    root = Path(assets_dir)
    if not root.is_dir():
        return []
    recs: list[SpeakerIdentityRecord] = []
    for npz_p in sorted(root.rglob("*.npz")):
        if npz_p.name.endswith(".neg.npz"):
            continue
        with np.load(str(npz_p)) as data:
            if "is_clean_target" in data and not bool(data["is_clean_target"].item()):
                continue
            gid = str(data["group_id"].item()) if "group_id" in data else npz_p.stem
            vp = np.asarray(data["voiceprint"], dtype=np.float32) if "voiceprint" in data else None
            fp = np.asarray(data["face_prototype"], dtype=np.float32) if "face_prototype" in data else None
            yt = gid if (len(gid) == 11 and ":" not in gid) else None
            nat_spk = gid.split(":", 1)[1] if ":" in gid else None
            recs.append(
                SpeakerIdentityRecord(
                    clip_id=npz_p.stem,
                    corpus=corpus,
                    split=split,
                    group_id=gid,
                    youtube_id=yt,
                    native_speaker_id=nat_spk,
                    voiceprint_192d=vp,
                    face_emb_512d=fp,
                )
            )
    return recs
