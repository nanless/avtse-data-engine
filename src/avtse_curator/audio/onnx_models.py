"""Production CUDA/CPU ONNX audio model suite for AV-TSE curation.

Wraps the four core server-verified ONNX models on `dev_a800_2gpus`:
  1. `Nemotron3Diarizer25Hz` : 10ms 8-speaker diarizer pooled onto the 25Hz (40ms) video frame grid
                               to emit exact `P_vad(t)` and `P_ovl(t)` (overlap probability).
  2. `ReDimNet2PlusSV`       : 192-D unpadded dynamic speaker verification encoder (`>=0.40s` native,
                               circular-wrap `<0.40s`, zero backwards reflect padding!).
  3. `BrouhahaAcousticsONNX` : 6.0s window acoustic estimator predicting `SNR (dB)` and `C50 (dB)`.
  4. `DNSMOSP835Scorer`      : Microsoft ITU-T P.835 (`SIG`, `BAK`, `OVRL`) + P.808 quality scorer.
"""
from __future__ import annotations

import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
import onnxruntime as ort
import torch


def _cuda_ep_available() -> bool:
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return False
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() in ("", "-1"):
        return False
    return True


def create_ort_session(
    onnx_path: str | Path,
    *,
    device_id: int = 0,
    gpu_mem_limit_gb: float = 4.0,
) -> ort.InferenceSession:
    p = Path(onnx_path)
    if not p.is_file():
        raise FileNotFoundError(f"ONNX model not found: {p}")
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if _cuda_ep_available():
        providers: list[Any] = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": int(device_id),
                    "gpu_mem_limit": int(float(gpu_mem_limit_gb) * (1024**3)),
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "cudnn_conv1d_pad_to_nc1d": "1",
                },
            ),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(p), sess_options=so, providers=providers)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        if not np.all(np.isfinite(arr)):
            return np.zeros_like(arr)
        n = float(np.linalg.norm(arr))
        return (arr / n).astype(np.float32) if n > 1e-8 else np.zeros_like(arr)
    row_finite = np.all(np.isfinite(arr), axis=1, keepdims=True)
    safe_arr = np.where(row_finite, arr, 0.0)
    norms = np.linalg.norm(safe_arr, axis=1, keepdims=True)
    valid = row_finite & (norms > 1e-8)
    return np.where(valid, safe_arr / np.maximum(norms, 1e-8), 0.0).astype(np.float32)


# ==============================================================================
# 1. NVIDIA Nemotron-3 Diarization ONNX -> 25Hz (40ms) VAD & Overlap Probability
# ==============================================================================

class Nemotron3Diarizer25Hz:
    """10ms 8-speaker Nemotron-3 ONNX diarizer pooled cleanly onto 25Hz (40ms = 4x10ms) frames."""

    LOG_ZERO_GUARD = 2.0**-24
    SUBSAMPLING = 8
    EMBED_DIM = 512
    CHUNK_ENC_FRAMES = 340       # 27.2s
    RIGHT_CTX_ENC_FRAMES = 40    # 3.2s
    MAX_CACHE_ENC_FRAMES = 304
    MEL_BUCKETS = (1024, 2048, 3040)

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        device_id: int = 0,
        gpu_mem_limit_gb: float = 4.0,
    ) -> None:
        p = Path(onnx_path)
        if p.is_dir():
            for rel in ("onnx/model.onnx", "model.onnx"):
                if (p / rel).is_file():
                    p = p / rel
                    break
        self._use_cuda_buckets = _cuda_ep_available()
        self.sess = create_ort_session(p, device_id=device_id, gpu_mem_limit_gb=gpu_mem_limit_gb)
        in_names = [i.name for i in self.sess.get_inputs()]
        self._in_feat = "input_features" if "input_features" in in_names else in_names[0]
        self._in_cache = "cached_embeds" if "cached_embeds" in in_names else in_names[1]
        self._in_mask = "attention_mask" if "attention_mask" in in_names else in_names[2]
        mel_fb = librosa.filters.mel(sr=16000, n_fft=512, n_mels=128, fmin=0.0, fmax=8000.0, norm="slaney")
        self.mel_filters = torch.from_numpy(mel_fb.astype(np.float32))
        self.window = torch.hann_window(400, periodic=False)

    def _extract_mel(self, wav_16k: np.ndarray) -> tuple[np.ndarray, int]:
        arr = np.ascontiguousarray(np.asarray(wav_16k, dtype=np.float32).reshape(-1))
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return np.zeros((1, 1, 128), dtype=np.float32), 0
        x = torch.from_numpy(arr).unsqueeze(0)
        if x.shape[1] > 1:
            x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], dim=1)
        stft = torch.stft(
            x, 512, hop_length=160, win_length=400, window=self.window, return_complex=True, center=True
        )
        mag2 = torch.view_as_real(stft).pow(2).sum(-1)
        mel = torch.log(self.mel_filters @ mag2 + self.LOG_ZERO_GUARD).permute(0, 2, 1)
        vf = len(arr) // 160
        if vf < mel.shape[1]:
            mel[:, vf:, :] = 0.0
        return mel.numpy().astype(np.float32, copy=False), int(vf)

    def _bucket_mel_len(self, raw_len: int) -> int:
        if not self._use_cuda_buckets:
            return raw_len
        for b in self.MEL_BUCKETS:
            if raw_len <= b:
                return b
        return int(math.ceil(raw_len / self.SUBSAMPLING) * self.SUBSAMPLING)

    def predict_10ms_probs(self, wav_16k: np.ndarray) -> np.ndarray:
        feats, vf = self._extract_mel(wav_16k)
        if vf <= 0:
            return np.zeros((0, 8), dtype=np.float32)
        chunk_mel = self.CHUNK_ENC_FRAMES * self.SUBSAMPLING
        rctx_mel = self.RIGHT_CTX_ENC_FRAMES * self.SUBSAMPLING
        T_mel = int(feats.shape[1])
        cached = np.zeros((1, 0, self.EMBED_DIM), dtype=np.float32)
        parts: list[np.ndarray] = []
        pos = 0
        while pos < vf:
            end_core = min(pos + chunk_mel, vf)
            end_ctx = min(end_core + rctx_mel, T_mel)
            raw_sub = np.ascontiguousarray(feats[:, pos:end_ctx, :], dtype=np.float32)
            raw_t = int(raw_sub.shape[1])
            pad_t = self._bucket_mel_len(raw_t)
            if pad_t > raw_t:
                sub_f = np.zeros((1, pad_t, raw_sub.shape[2]), dtype=np.float32)
                sub_f[:, :raw_t, :] = raw_sub
            else:
                sub_f = raw_sub
            am_mel = np.zeros((1, sub_f.shape[1]), dtype=np.int64)
            am_mel[:, : max(0, min(end_ctx, vf) - pos)] = 1
            am_enc = am_mel[:, :: self.SUBSAMPLING]
            n_c = int(cached.shape[1])
            amask = (
                np.concatenate([np.ones((1, n_c), dtype=np.int64), am_enc], axis=1)
                if n_c > 0
                else np.ascontiguousarray(am_enc, dtype=np.int64)
            )
            outs = self.sess.run(
                None, {self._in_feat: sub_f, self._in_cache: cached, self._in_mask: amask}
            )
            out_l = np.asarray(outs[0], dtype=np.float32)
            n_core = end_core - pos
            s_l = n_c * self.SUBSAMPLING
            parts.append(out_l[0, s_l : s_l + n_core])
            if len(outs) > 1 and outs[1] is not None:
                ce = np.asarray(outs[1], dtype=np.float32)
                nce = math.ceil(n_core / self.SUBSAMPLING)
                cached = np.ascontiguousarray(
                    np.concatenate([cached, ce[:, :nce, :]], axis=1)[:, -self.MAX_CACHE_ENC_FRAMES :, :],
                    dtype=np.float32,
                )
            pos = end_core
        logits = np.concatenate(parts, axis=0)[:vf]
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)

    def predict_25hz_vad_and_overlap(self, wav_16k: np.ndarray, n_frames_25hz: int) -> tuple[np.ndarray, np.ndarray]:
        """Return `(p_vad_25hz, p_ovl_25hz)` aligned to `n_frames_25hz` video frames (4x10ms each)."""
        if n_frames_25hz <= 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
        probs_10ms = self.predict_10ms_probs(wav_16k)
        return pool_10ms_probs_to_25hz_vad_and_overlap(probs_10ms, n_frames_25hz)


def _medfilt3_1d(x: np.ndarray) -> np.ndarray:
    """Edge-padded 3-tap (120ms @ 25Hz) median filter removing 1-frame slot-handover glitches."""
    if len(x) < 3:
        return x.astype(np.float32, copy=True)
    padded = np.pad(x.astype(np.float32), (1, 1), mode="edge")
    return np.median(
        np.stack([padded[:-2], padded[1:-1], padded[2:]], axis=1), axis=1
    ).astype(np.float32)


def pool_10ms_probs_to_25hz_vad_and_overlap(
    probs_10ms: np.ndarray,
    n_frames_25hz: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool 10ms 8-speaker probabilities `(T_10ms, 8)` onto 25Hz `(n_frames_25hz,)` grid.

    Reverberation-invariance invariant:
      - `p_vad_25hz` takes max over 8 slots at 10ms BEFORE averaging 4x10ms (immune to mid-frame slot flips).
      - `p_ovl_25hz` averages per speaker slot over 4x10ms BEFORE taking 2nd-largest slot + 3-tap median
        filter, attenuating isolated 10ms diffuse room-reflection spikes by 4x while passing genuine
        >=80-120ms 2-speaker crosstalk unattenuated.
    """
    if n_frames_25hz <= 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    target_10ms = n_frames_25hz * 4
    padded = np.zeros((target_10ms, 8), dtype=np.float32)
    copy_n = min(target_10ms, int(probs_10ms.shape[0]))
    if copy_n > 0:
        padded[:copy_n] = probs_10ms[:copy_n]
        if copy_n < target_10ms:
            padded[copy_n:] = probs_10ms[copy_n - 1 : copy_n]

    blk = padded.reshape(n_frames_25hz, 4, 8)
    p_vad_25hz = blk.max(axis=2).mean(axis=1).astype(np.float32)
    slot_mean_25hz = blk.mean(axis=1)
    p_ovl_raw = np.partition(slot_mean_25hz, -2, axis=1)[:, -2].astype(np.float32)
    p_ovl_25hz = _medfilt3_1d(p_ovl_raw)
    return p_vad_25hz, p_ovl_25hz


# ==============================================================================
# 2. ReDimNet2-Plus FP32 ONNX -> 192-D Unpadded Speaker Embeddings
# ==============================================================================

class ReDimNet2PlusSV:
    """192-D speaker encoder with fixed-shape CUDA bucket sessions eliminating cuDNN re-search stalls."""

    MIN_SAMPLES = 6400
    FIXED_BUCKETS = (9600, 19200)  # 0.60s (15f short veto) and 1.20s (30f baseline)
    MAX_BATCH_SAMPLES = 16 * 24000

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        device_id: int = 0,
        gpu_mem_limit_gb: float = 4.0,
        fixed_batch_size: int = 16,
    ) -> None:
        p = Path(onnx_path)
        if p.is_dir():
            for rel in ("speaker/redimnet2_plus_fp32.onnx", "redimnet2_plus_fp32.onnx", "model.onnx"):
                if (p / rel).is_file():
                    p = p / rel
                    break
        self._onnx_path = p
        self._device_id = int(device_id)
        self._gpu_mem_limit_gb = float(gpu_mem_limit_gb)
        self._fixed_batch_size = max(1, int(fixed_batch_size))
        self._use_fixed_cuda_buckets = _cuda_ep_available()
        self.sess = create_ort_session(p, device_id=self._device_id, gpu_mem_limit_gb=self._gpu_mem_limit_gb)
        self.in_name = self.sess.get_inputs()[0].name
        self.embedding_dim = 192
        self._bucket_sessions: dict[int, ort.InferenceSession] = {19200: self.sess}
        self._dynamic_sess: ort.InferenceSession | None = None

    def _get_session_for_length(self, slen: int) -> ort.InferenceSession:
        if not self._use_fixed_cuda_buckets:
            return self.sess
        if slen in self.FIXED_BUCKETS:
            sess = self._bucket_sessions.get(slen)
            if sess is None:
                sess = create_ort_session(
                    self._onnx_path,
                    device_id=self._device_id,
                    gpu_mem_limit_gb=min(self._gpu_mem_limit_gb, 2.0),
                )
                self._bucket_sessions[slen] = sess
            return sess
        if self._dynamic_sess is None:
            self._dynamic_sess = create_ort_session(
                self._onnx_path,
                device_id=self._device_id,
                gpu_mem_limit_gb=min(self._gpu_mem_limit_gb, 2.0),
            )
        return self._dynamic_sess

    @staticmethod
    def _circular_wrap(a: np.ndarray, target_len: int) -> np.ndarray:
        # Forward circular wrap — NEVER backwards reflect padding!
        reps = (target_len + len(a) - 1) // len(a)
        return np.ascontiguousarray(np.tile(a, reps)[:target_len], dtype=np.float32)

    def _prep_segment(self, seg: np.ndarray, max_samples: int = 240000) -> np.ndarray | None:
        a = np.ascontiguousarray(np.asarray(seg, dtype=np.float32).reshape(-1))
        if a.size < 1600 or not np.all(np.isfinite(a)):
            return None
        if float(np.sqrt(np.mean(a.astype(np.float64) ** 2))) < 1e-6:
            return None
        if len(a) > max_samples:
            off = (len(a) - max_samples) // 2
            return np.ascontiguousarray(a[off : off + max_samples], dtype=np.float32)
        if self._use_fixed_cuda_buckets:
            if len(a) <= self.FIXED_BUCKETS[0]:
                return self._circular_wrap(a, self.FIXED_BUCKETS[0]) if len(a) < self.FIXED_BUCKETS[0] else a
            if len(a) <= self.FIXED_BUCKETS[1]:
                return self._circular_wrap(a, self.FIXED_BUCKETS[1]) if len(a) < self.FIXED_BUCKETS[1] else a
            return a
        if len(a) < self.MIN_SAMPLES:
            return self._circular_wrap(a, self.MIN_SAMPLES)
        return a

    def embed_segments(self, segments: Sequence[np.ndarray], batch_size: int = 16) -> np.ndarray:
        n = len(segments)
        if n == 0:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        by_len: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
        for i, s in enumerate(segments):
            prep = self._prep_segment(s)
            if prep is not None:
                by_len[len(prep)].append((i, prep))

        out = np.zeros((n, self.embedding_dim), dtype=np.float32)
        for slen, items in sorted(by_len.items()):
            sess = self._get_session_for_length(slen)
            use_fixed_b = self._use_fixed_cuda_buckets and (slen in self.FIXED_BUCKETS)
            cs = self._fixed_batch_size if use_fixed_b else min(max(1, int(batch_size)), max(1, self.MAX_BATCH_SAMPLES // slen))
            for k0 in range(0, len(items), cs):
                sub = items[k0 : k0 + cs]
                n_real = len(sub)
                if use_fixed_b and n_real < cs:
                    pad_row = sub[0][1]
                    xb = np.empty((cs, slen), dtype=np.float32)
                    for r_i, (_, w) in enumerate(sub):
                        xb[r_i] = w
                    xb[n_real:] = pad_row
                else:
                    xb = np.stack([w for _, w in sub], axis=0).astype(np.float32, copy=False)
                raw_eb = np.asarray(sess.run(None, {self.in_name: xb})[0], dtype=np.float32)[:n_real]
                eb = l2_normalize(raw_eb)
                for (orig_i, _), vec in zip(sub, eb):
                    out[orig_i] = vec
        return out

    def embed_one(self, wav_16k: np.ndarray) -> np.ndarray:
        return self.embed_segments([wav_16k], batch_size=1)[0]


# ==============================================================================
# 3. Brouhaha ONNX -> Frame-Level SNR (dB) and Reverberation C50 (dB)
# ==============================================================================

class BrouhahaAcousticsONNX:
    """Predicts median active-speech `SNR (dB)` and room clarity `C50 (dB)` over 6.0s windows."""

    WIN_SAMPLES = 96000

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        device_id: int = 0,
        gpu_mem_limit_gb: float = 2.0,
    ) -> None:
        self.sess = create_ort_session(onnx_path, device_id=device_id, gpu_mem_limit_gb=gpu_mem_limit_gb)
        self.in_name = self.sess.get_inputs()[0].name

    def score_clip(self, wav_16k: np.ndarray) -> tuple[float | None, float | None, bool]:
        arr = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        L = len(arr)
        if L < 1600 or not np.all(np.isfinite(arr)):
            return None, None, False
        if float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))) < 1e-7:
            return None, None, False
        W = self.WIN_SAMPLES
        if L < W:
            # Zero-pad (NEVER backwards reflect padding, which injects synthetic pre-echo into C50!)
            windows = [(np.pad(arr, (0, W - L), mode="constant").astype(np.float32), L / 16000.0)]
        elif L <= 2 * W:
            windows = [(arr[:W], 6.0), (arr[-W:], 6.0)]
        else:
            windows = [(arr[st : st + W], 6.0) for st in np.linspace(0, L - W, 3).astype(int)]

        xb = np.stack([w for w, _ in windows], axis=0)[:, None, :].astype(np.float32, copy=False)
        yb = self.sess.run(None, {self.in_name: xb})[0]
        snrs: list[np.ndarray] = []
        c50s: list[np.ndarray] = []
        for (_, valid_s), out in zip(windows, yb):
            nf = max(1, int(round(valid_s / 6.0 * out.shape[0])))
            o = out[:nf]
            vad, snr, c50 = o[:, 0], o[:, 1], o[:, 2]
            m = (vad >= 0.5) & np.isfinite(snr) & np.isfinite(c50)
            if np.any(m):
                snrs.append(snr[m])
                c50s.append(c50[m])
        if snrs and sum(len(s) for s in snrs) >= 3:
            s_med = float(np.median(np.concatenate(snrs)))
            c_med = float(np.median(np.concatenate(c50s)))
            return (
                round(float(np.clip(s_med, -10.0, 60.0)), 2),
                round(float(np.clip(c_med, -10.0, 65.0)), 2),
                True,
            )
        return None, None, False


# ==============================================================================
# 4. Microsoft DNSMOS ITU-T P.835 (`SIG`, `BAK`, `OVRL`) + P.808 ONNX
# ==============================================================================

@dataclass(frozen=True)
class DNSMOSScores:
    sig: float
    bak: float
    ovrl: float
    p808: float


class DNSMOSP835Scorer:
    """Exact Microsoft DNS-Challenge P.835 polynomial-calibrated non-intrusive speech quality scorer."""

    INPUT_SAMPLES = int(9.01 * 16000)  # 144160

    P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
    P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.00524390])
    P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])

    def __init__(
        self,
        primary_onnx_path: str | Path,
        p808_onnx_path: str | Path | None = None,
        *,
        device_id: int = 0,
        gpu_mem_limit_gb: float = 1.5,
    ) -> None:
        self.primary_sess = create_ort_session(
            primary_onnx_path, device_id=device_id, gpu_mem_limit_gb=gpu_mem_limit_gb
        )
        self.p_in = self.primary_sess.get_inputs()[0].name
        self.p808_sess: ort.InferenceSession | None = None
        if p808_onnx_path is not None and Path(p808_onnx_path).is_file():
            self.p808_sess = create_ort_session(
                p808_onnx_path, device_id=device_id, gpu_mem_limit_gb=min(gpu_mem_limit_gb, 1.0)
            )
            self.p808_in = self.p808_sess.get_inputs()[0].name

    @staticmethod
    def _p808_melspec(audio_seg: np.ndarray) -> np.ndarray:
        mel = librosa.feature.melspectrogram(
            y=audio_seg, sr=16000, n_fft=321, hop_length=160, n_mels=120
        )
        ref_val = max(float(np.max(mel)), 1e-10)
        mel_db = (librosa.power_to_db(mel, ref=ref_val) + 40.0) / 40.0
        return mel_db.T.astype(np.float32)

    def score_clip(self, wav_16k: np.ndarray) -> DNSMOSScores:
        audio = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        if audio.size < 800 or not np.all(np.isfinite(audio)):
            return DNSMOSScores(sig=1.0, bak=1.0, ovrl=1.0, p808=1.0)
        if float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) < 1e-7:
            return DNSMOSScores(sig=1.0, bak=1.0, ovrl=1.0, p808=1.0)

        # Exact single-window circular tile for <9.01s clips (eliminates up to 9x redundant hop evaluations
        # and avoids over-counting circular wrap boundary seams on 4.5s-9.0s clips).
        if len(audio) < self.INPUT_SAMPLES:
            reps = (self.INPUT_SAMPLES + len(audio) - 1) // len(audio)
            audio = np.ascontiguousarray(np.tile(audio, reps)[: self.INPUT_SAMPLES], dtype=np.float32)

        hop = 16000
        n_hops = max(1, int(math.floor(len(audio) / 16000.0 - 9.01)) + 1)
        sigs, baks, ovrs, p808s = [], [], [], []
        for idx in range(n_hops):
            seg = audio[idx * hop : idx * hop + self.INPUT_SAMPLES]
            if len(seg) < self.INPUT_SAMPLES:
                continue
            raw_sig, raw_bak, raw_ovr = self.primary_sess.run(
                None, {self.p_in: seg[None, :].astype(np.float32)}
            )[0][0]
            sigs.append(float(self.P_SIG(raw_sig)))
            baks.append(float(self.P_BAK(raw_bak)))
            ovrs.append(float(self.P_OVR(raw_ovr)))
            if self.p808_sess is not None:
                m808 = self._p808_melspec(seg[:-160])[None, :, :]
                p808s.append(float(self.p808_sess.run(None, {self.p808_in: m808})[0][0][0]))

        if not sigs:
            return DNSMOSScores(sig=1.0, bak=1.0, ovrl=1.0, p808=1.0)

        return DNSMOSScores(
            sig=round(float(np.clip(np.mean(sigs), 1.0, 5.0)), 3),
            bak=round(float(np.clip(np.mean(baks), 1.0, 5.0)), 3),
            ovrl=round(float(np.clip(np.mean(ovrs), 1.0, 5.0)), 3),
            p808=round(float(np.clip(np.mean(p808s), 1.0, 5.0)), 3) if p808s else 0.0,
        )
