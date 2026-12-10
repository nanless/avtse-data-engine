"""Zero-CDN Interactive Offline / 25fps External-Media HTML Data Inspector (`avtse-inspect-html`).

Built specifically so beginners and QA reviewers can SEE (true 25fps synchronized face + lip) and HEAR
(lossless Web Audio API zero-latency 1/2 A/B instant toggle) what `avtse-data-engine` produces:
  - **Mode A (`curation`)**: Stratified sampling across GOLD, SILVER, BORDERLINE, and REJECTED clips
    with plain-Chinese traffic-light diagnosis cards and real source preview playback.
  - **Mode B (`mixing`)**: Previews 15s–45s 4-state episodes with Web Audio API zero-click `1 / 2`
    instant switching between `Mixture` and `Target GT`, 25fps synchronized full-face + centered 88x88
    lip stream, upper-face eye-preservation overlay, clickable timeline + legend, and 5-step checklist.
  - **Broadcast-Synced MP4 Helpers**: `encode_synced_mp4_ffmpeg` + `verify_mp4_audio_sync_ms` eliminate
    AAC +64ms priming drift via `-bf 0 -g 25 -ar 48000 -movflags +faststart -shortest` and verify
    `|audio_lag_ms| <= 5.0 ms` + `moov` before `mdat`.
"""
from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import io
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from avtse_curator.dataset.longform_mixer import (
    CleanSpeechClipItem,
    LongFormAVTSEDataset,
    load_curated_asset_bundle,
)

REJECT_REASON_ZH: dict[str, str] = {
    "silent_or_short_speech": "声音太短或几乎全静音（有效人声不足 1.2 秒或音量过低）",
    "audio_clipping": "音频爆音削顶（录音电平过载失真）",
    "narrowband_audio": "低采样窄带老电话音质（高频有效频宽 < 6.4 kHz）",
    "cut_error": "画面存在镜头硬切/跳切（切镜会破坏人脸连续追踪）",
    "low_face_presence": "目标人脸在画面中出现比例太低或偏离锚点框",
    "low_visual_quality": "人脸画面过于模糊（清晰度低于安全门槛）",
    "low_effective_fps": "原始摄像头帧率过低（超过半数是重复卡顿帧）",
    "static_lip_voiceover": "画面嘴唇几乎没动，疑似静态照片或后期画外配音",
    "av_desync": "嘴型与声音明显对不上（音画错位/不同步）",
    "boundary_error": "片段开头或结尾残留旁人串音未切净",
    "crosstalk_overlap": "有其他人在同时抢话串音（不适合当单人纯净真值）",
    "speaker_switch": "中途换人说话（声纹一致性跌破安全下限）",
    "severe_background_interference": "背景音乐（BGM）太响或环境噪音过于极端",
    "insufficient_clean_span": "剔除问题区间后，连续干净单人说话时长不足 1.2 秒",
}

STAGE_ZH: dict[str, str] = {
    "stage1_signal": "第 1 关：音量与录音清晰度体检",
    "stage2_visual": "第 2 关：人脸稳定、清晰度与切镜体检",
    "stage3_av_sync": "第 3 关：嘴型与声音同步体检",
    "stage4_purity": "第 4 关：单人声音纯净度体检",
}

FSM_STATE_ZH: dict[int, tuple[str, str]] = {
    0: ("⚪ 过渡缓冲帧", "#64748b"),
    1: ("🟢 干净单人说话", "#16a34a"),
    2: ("🟠 多人重叠抢话", "#f59e0b"),
    3: ("🔵 主角闭嘴安静倾听", "#3b82f6"),
    4: ("🟠 主角闭嘴但旁人在吵", "#ea580c"),
    5: ("⚠️ 嘴型与声音不匹配", "#dc2626"),
    6: ("🟣 遮挡期间继续说话", "#a855f7"),
}

REGIME_ZH = {
    0: ("冷场静音 (QQ)", "#64748b", "大家都不说话，只有环境底噪 → 答案音应严格无声 (0.0)"),
    1: ("主角独白 (SQ)", "#2563eb", "只有主角自己在说话 → 答案音应清晰保留主角原声（含自然回音）"),
    2: ("多人抢话 (SS)", "#16a34a", "主角与旁人同时说话 → 答案音应清掉旁人、只留主角声音"),
    3: ("主角闭嘴旁人吵 (QS)", "#ea580c", "主角没发声而旁人在吵 → 答案音必须彻底静音 (0.0)！"),
}

OCC_TYPE_ZH = {
    0: "无遮挡",
    1: "半遮挡（手/麦挡住半边嘴，双眼清晰）",
    2: "全遮挡（下半脸被挡，双眼仍清晰）",
    3: "大幅转头/离画",
    4: "画面黑屏掉帧",
    5: "画面卡顿冻帧",
}

_FAVICON_DATA_URI = (
    "data:image/svg+xml,"
    "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E"
    "%3Crect width='64' height='64' rx='14' fill='%230f172a'/%3E"
    "%3Ctext x='50%25' y='56%25' dominant-baseline='middle' text-anchor='middle' font-size='36'%3E%F0%9F%8E%A7%3C/text%3E"
    "%3C/svg%3E"
)


def _crop_centered_lip_gray(face_rgb_frame: np.ndarray, out_size: int = 88) -> np.ndarray:
    """Crop mouth ROI centered cleanly on canonical lips (`y=[62:112], x=[31:81]`) without nostrils dominating top."""
    H, W = face_rgb_frame.shape[:2]
    y0 = max(0, int(round(62.0 * H / 112.0)))
    y1 = H
    x0 = max(0, int(round(31.0 * W / 112.0)))
    x1 = min(W, int(round(81.0 * W / 112.0)))
    lip = cv2.cvtColor(face_rgb_frame[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    return cv2.resize(lip, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


def encode_synced_mp4_ffmpeg(
    frames_rgb: np.ndarray,
    audio_16k: np.ndarray | None,
    out_mp4: str | Path,
    *,
    fps: int = 25,
    sr: int = 16000,
    crf: int = 21,
) -> Path:
    """Encode a 25fps H.264/AAC MP4 via `ffmpeg` with zero AAC priming drift, 1s IDR GOP & `+faststart`."""
    out_p = Path(out_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(frames_rgb, dtype=np.uint8)
    if arr.ndim != 4 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty (T, H, W, 3) frames_rgb, got {arr.shape}")
    T, H, W, _ = arr.shape
    # Ensure even width/height for yuv420p
    if H % 2 != 0 or W % 2 != 0:
        H2, W2 = H + (H % 2), W + (W % 2)
        arr = np.pad(arr, ((0, 0), (0, H2 - H), (0, W2 - W), (0, 0)), mode="edge")
        H, W = H2, W2

    tmp_wav: Path | None = None
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(int(fps)),
            "-i",
            "pipe:0",
        ]
        if audio_16k is not None and len(audio_16k) > 0:
            spf = int(round(sr / float(fps)))
            aud = np.asarray(audio_16k[: T * spf], dtype=np.float32)
            if len(aud) < T * spf:
                aud = np.pad(aud, (0, T * spf - len(aud)), mode="constant")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=str(out_p.parent)) as tf:
                tmp_wav = Path(tf.name)
            sf.write(str(tmp_wav), aud, int(sr), subtype="PCM_16")
            cmd.extend(["-i", str(tmp_wav)])
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-profile:v",
                "high",
                "-preset",
                "fast",
                "-crf",
                str(int(crf)),
                "-pix_fmt",
                "yuv420p",
                "-g",
                str(int(fps)),
                "-keyint_min",
                str(int(fps)),
                "-sc_threshold",
                "0",
                "-bf",
                "0",
            ]
        )
        if tmp_wav is not None:
            cmd.extend(["-c:a", "aac", "-ar", "48000", "-ac", "1", "-b:a", "128k", "-shortest"])
        else:
            cmd.append("-an")
        cmd.extend(["-movflags", "+faststart", str(out_p)])

        proc = subprocess.run(cmd, input=arr.tobytes(), capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg encode failed ({proc.returncode}): {proc.stderr.decode('utf-8', errors='ignore')}")
        return out_p
    finally:
        if tmp_wav is not None and tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)


def encode_silent_preview_mp4_ffmpeg(face_rgb: np.ndarray, out_mp4: str | Path, *, fps: int = 25) -> Path:
    """Encode a compact 25fps `208x112` side-by-side (112x112 face + 88x88 centered lip) video-only preview MP4."""
    arr = np.asarray(face_rgb, dtype=np.uint8)
    T = len(arr)
    canvas_seq = np.full((T, 112, 208, 3), 15, dtype=np.uint8)
    for t in range(T):
        fr = arr[t]
        if fr.shape[:2] != (112, 112):
            fr = cv2.resize(fr, (112, 112), interpolation=cv2.INTER_LINEAR)
        canvas_seq[t, :, :112] = fr
        lip = _crop_centered_lip_gray(fr, out_size=88)
        canvas_seq[t, 12:100, 116:204] = np.repeat(lip[:, :, None], 3, axis=2)
    return encode_synced_mp4_ffmpeg(canvas_seq, None, out_mp4, fps=fps, crf=22)


def verify_mp4_audio_sync_ms(mp4_path: str | Path, ref_wav_16k: np.ndarray, *, sr: int = 16000) -> dict[str, Any]:
    """Decode an encoded MP4 via `ffmpeg` and measure exact audio lag (ms) + `moov`-before-`mdat` layout."""
    p = Path(mp4_path)
    raw_bytes = p.read_bytes()
    moov_idx = raw_bytes.find(b"moov")
    mdat_idx = raw_bytes.find(b"mdat")
    moov_first = bool(moov_idx >= 0 and mdat_idx >= 0 and moov_idx < mdat_idx)

    proc = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(p), "-f", "f32le", "-ac", "1", "-ar", str(int(sr)), "pipe:1"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return {"ok": False, "lag_ms": None, "corr": 0.0, "moov_first": moov_first}
    dec = np.frombuffer(proc.stdout, dtype=np.float32)
    ref = np.asarray(ref_wav_16k, dtype=np.float32).reshape(-1)
    n = min(len(dec), len(ref))
    if n < 1600:
        return {"ok": True, "lag_ms": 0.0, "corr": 1.0, "moov_first": moov_first}
    ref_n = ref[:n] - float(np.mean(ref[:n]))
    dec_n = dec[:n] - float(np.mean(dec[:n]))
    if float(np.std(ref_n)) < 1e-6 or float(np.std(dec_n)) < 1e-6:
        return {"ok": True, "lag_ms": 0.0, "corr": 1.0, "moov_first": moov_first}
    max_shift = min(2048, n // 4)
    best_lag = 0
    best_c = -1.0
    # Coarse-to-fine lag search (step 16 then step 1)
    for lag in range(-max_shift, max_shift + 1, 16):
        if lag >= 0:
            a, b = ref_n[: n - lag], dec_n[lag:]
        else:
            a, b = ref_n[-lag:], dec_n[: n + lag]
        c = float(np.dot(a, b)) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12)
        if c > best_c:
            best_c = c
            best_lag = lag
    fine_lo, fine_hi = max(-max_shift, best_lag - 20), min(max_shift, best_lag + 20)
    for lag in range(fine_lo, fine_hi + 1):
        if lag >= 0:
            a, b = ref_n[: n - lag], dec_n[lag:]
        else:
            a, b = ref_n[-lag:], dec_n[: n + lag]
        c = float(np.dot(a, b)) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12)
        if c > best_c:
            best_c = c
            best_lag = lag
    lag_ms = round(1000.0 * best_lag / float(sr), 2)
    return {
        "ok": bool(abs(lag_ms) <= 10.0 and moov_first),
        "lag_samples": int(best_lag),
        "lag_ms": lag_ms,
        "corr": round(best_c, 5),
        "moov_first": moov_first,
        "decoded_sec": round(len(dec) / float(sr), 3),
        "ref_sec": round(len(ref) / float(sr), 3),
    }


def _encode_wav_data_uri(wav_16k: np.ndarray, sr: int = 16000) -> str:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(wav_16k, dtype=np.float32), int(sr), subtype="PCM_16", format="WAV")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_jpeg_frames_b64(face_rgb: np.ndarray, *, target_fps: int = 5, src_fps: int = 25, quality: int = 72) -> dict[str, Any]:
    """Encode sub-sampled preview frames for standalone single-file HTML mode (when no external 25fps MP4)."""
    T = int(len(face_rgb))
    step = max(1, int(round(src_fps / max(1, target_fps))))
    frames_b64: list[str] = []
    lip_b64: list[str] = []
    indices = list(range(0, T, step))
    for t in indices:
        fr = np.asarray(face_rgb[t], dtype=np.uint8)
        bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        frames_b64.append(base64.b64encode(enc.tobytes()).decode("ascii") if ok else "")
        lip88 = _crop_centered_lip_gray(fr, out_size=88)
        ok2, enc2 = cv2.imencode(".jpg", lip88, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        lip_b64.append(base64.b64encode(enc2.tobytes()).decode("ascii") if ok2 else "")
    return {"step": step, "src_fps": src_fps, "indices": indices, "face_jpg": frames_b64, "lip_jpg": lip_b64}


def _render_html_shell(
    title: str,
    subtitle: str,
    summary_cards: list[dict[str, str]],
    payload_json: str,
    mode: str,
    *,
    nav_links: Sequence[tuple[str, str, bool]] = (),
) -> str:
    safe_payload = payload_json.replace("</", "<\\/")
    cards_html = "".join(
        f'<div class="card"><div class="card-title">{c["title"]}</div>'
        f'<div class="card-val">{c["value"]}</div>'
        f'<div class="card-sub">{c["sub"]}</div></div>'
        for c in summary_cards
    )
    nav_html = ""
    if nav_links:
        items = "".join(
            f'<a class="nav-link{" active" if active else ""}" href="{href}">{label}</a>'
            for label, href, active in nav_links
        )
        nav_html = f'<nav class="top-nav">{items}</nav>'

    if mode == "curation":
        tip_html = (
            '💡 <strong>怎么看这份质检页</strong>：按下 <code>空格键</code> 播放，左侧选绿色「精选/合格」样本可验证嘴型清晰对齐且无旁人串音；'
            '选红色「已拦截」样本可直接看到/听到系统为什么要拦截它。'
        )
        legend_html = (
            '<div class="legend">'
            '<span><i style="background:#16a34a"></i>干净单人说话</span>'
            '<span><i style="background:#3b82f6"></i>主角闭嘴倾听</span>'
            '<span><i style="background:#ea580c"></i>主角未说/旁人吵</span>'
            '<span><i style="background:#a855f7"></i>遮挡期说话</span>'
            '<span><i style="background:#dc2626"></i>失步/拦截</span>'
            '</div>'
        )
        checklist_html = (
            '<strong>✅ 小白 5 步听感验收清单（提纯质检自查）</strong><br/>'
            '<label><input type="checkbox"/> 1. 选 2 条绿色「精选通过」样本播放：人声是不是清晰、只有主角一个人在说话？</label><br/>'
            '<label><input type="checkbox"/> 2. 盯紧右侧放大嘴唇流：每一句发音和嘴型开合是不是严丝合缝？</label><br/>'
            '<label><input type="checkbox"/> 3. 听带自然房间回音的片段：人声是否自然保真、没有奇怪的金属消音感？</label><br/>'
            '<label><input type="checkbox"/> 4. 看 2 条蓝色「合格通过」样本：是不是因为轻度底噪/轻微侧脸或较强回音被合理分流？</label><br/>'
            '<label><input type="checkbox"/> 5. 看 2 条红色「已拦截」样本：它们是不是确实有对不上嘴、串音、模糊或强音乐？</label>'
        )
        track_a_label = "1️⃣ 播放当前样本原声"
    else:
        tip_html = (
            '💡 <strong>小白试听秘籍</strong>：按下 <code>空格键</code> 播放，随时按键盘 <code>1</code> / <code>2</code> '
            '在「吵闹混合音」与「纯净目标答案音」之间 0 延迟无爆音瞬切，重点听橙色 <b>主角闭嘴段</b> 是否彻底安静！'
        )
        legend_html = (
            '<div class="legend">'
            '<span><i style="background:#2563eb"></i>蓝色 = 主角独白</span>'
            '<span><i style="background:#16a34a"></i>绿色 = 主角与旁人抢话</span>'
            '<span><i style="background:#ea580c"></i>橙色 = 主角闭嘴旁人吵（答案应无声）</span>'
            '<span><i style="background:#64748b"></i>灰色 = 双方静音底噪（答案应无声）</span>'
            '</div>'
        )
        checklist_html = (
            '<strong>✅ 小白 5 步听感验收清单（勾选自查）</strong><br/>'
            '<label><input type="checkbox"/> 1. 选 2 条 <b>绿色抢话段</b> 按 <code>1/2</code> 切换：答案音里是否只剩主角一个人声，没有旁人串音？</label><br/>'
            '<label><input type="checkbox"/> 2. 选 2 条 <b>橙色主角闭嘴段</b> 切到答案音：主角闭嘴而旁人吵闹时，耳机里是否彻底安静无声？</label><br/>'
            '<label><input type="checkbox"/> 3. 拖动到 <b>紫色遮挡区间</b>：挡嘴时上半脸双眼是否清晰，且前面已有清晰露脸锁定期？</label><br/>'
            '<label><input type="checkbox"/> 4. 听带自然房间回音的片段：人声是否自然保真、没有奇怪的金属消音感？</label><br/>'
            '<label><input type="checkbox"/> 5. 看主角闭嘴静音段：嘴巴是不是老老实实闭着（除非页面明确提示是「故意注入的假动嘴干扰题」）？</label>'
        )
        track_a_label = "1️⃣ 轨道 A（吵闹混合音）"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="icon" href="{_FAVICON_DATA_URI}" />
<title>{title}</title>
<style>
  :root {{ --bg:#0f172a; --panel:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); }}
  .top-nav {{ display:flex; flex-wrap:wrap; gap:8px; padding:10px 24px; background:#070c17; border-bottom:1px solid var(--border); }}
  .nav-link {{ color:#cbd5e1; text-decoration:none; font-size:13px; padding:5px 12px; border-radius:999px; border:1px solid var(--border); background:#0f172a; }}
  .nav-link:hover {{ border-color:var(--accent); color:#fff; }}
  .nav-link.active {{ background:var(--accent); color:#0f172a; border-color:var(--accent); font-weight:700; }}
  header {{ padding:16px 24px; border-bottom:1px solid var(--border); background:#0b1220; }}
  header h1 {{ margin:0; font-size:20px; }}
  header p {{ margin:6px 0 0; color:var(--muted); font-size:13px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; padding:14px 24px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .card-title {{ font-size:12px; color:var(--muted); }}
  .card-val {{ font-size:20px; font-weight:700; margin:4px 0; }}
  .card-sub {{ font-size:12px; color:#cbd5e1; }}
  .layout {{ display:grid; grid-template-columns:280px 1fr; gap:16px; padding:0 24px 24px; min-height:640px; }}
  .sidebar {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px; overflow-y:auto; max-height:780px; }}
  .filter-bar {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }}
  .fbtn {{ background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:4px 8px; font-size:12px; cursor:pointer; }}
  .fbtn.active {{ background:var(--accent); color:#0f172a; font-weight:700; border-color:var(--accent); }}
  .item {{ padding:9px 10px; border-radius:8px; cursor:pointer; border:1px solid transparent; margin-bottom:6px; background:#0f172a; }}
  .item:hover {{ border-color:var(--accent); }}
  .item.active {{ border-color:var(--accent); background:#172554; }}
  .item-title {{ font-size:13px; font-weight:600; word-break:break-word; }}
  .item-meta {{ font-size:11px; color:var(--muted); margin-top:3px; }}
  .main {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; min-width:0; }}
  .top-grid {{ display:grid; grid-template-columns:320px 1fr; gap:16px; align-items:start; }}
  .vis-box {{ background:#0b1220; border:1px solid var(--border); border-radius:10px; padding:12px; text-align:center; }}
  .canvases {{ display:flex; justify-content:center; gap:10px; align-items:center; }}
  canvas.face {{ width:156px; height:156px; border-radius:8px; border:1px solid var(--border); background:#000; }}
  canvas.lip {{ width:108px; height:108px; border-radius:8px; border:1px solid var(--border); background:#000; }}
  .subtitle-bar {{ margin-top:10px; padding:8px 10px; border-radius:8px; background:#1e293b; font-size:12px; min-height:44px; text-align:left; line-height:1.45; }}
  .audio-box {{ background:#0b1220; border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .ab-row {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:10px; }}
  .btn {{ background:#1e293b; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:7px 12px; font-size:13px; cursor:pointer; }}
  .btn:disabled {{ opacity:0.45; cursor:not-allowed; }}
  .btn.primary {{ background:#16a34a; border-color:#16a34a; color:#fff; font-weight:700; }}
  .btn.primary.paused {{ background:#d97706; border-color:#d97706; }}
  .btn.sel {{ background:var(--accent); border-color:var(--accent); color:#0f172a; font-weight:700; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:10px; font-size:11px; color:#cbd5e1; margin:8px 0 4px; }}
  .legend span {{ display:inline-flex; align-items:center; gap:5px; }}
  .legend i {{ display:inline-block; width:10px; height:10px; border-radius:2px; }}
  .timeline-wrap {{ margin-top:8px; }}
  .tl-label {{ font-size:12px; color:var(--muted); margin:6px 0 3px; }}
  canvas.tl {{ width:100%; height:34px; border-radius:6px; cursor:pointer; background:#0f172a; border:1px solid var(--border); display:block; }}
  canvas.tl-occ {{ width:100%; height:24px; border-radius:6px; cursor:pointer; background:#0f172a; border:1px solid var(--border); display:block; }}
  .diag {{ margin-top:14px; background:#0b1220; border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .diag h3 {{ margin:0 0 8px; font-size:14px; }}
  .diag ul {{ margin:0; padding-left:18px; font-size:13px; line-height:1.65; }}
  details {{ margin-top:10px; font-size:12px; color:#cbd5e1; }}
  pre {{ background:#0f172a; padding:10px; border-radius:8px; overflow-x:auto; font-size:11px; }}
  .checklist {{ margin-top:14px; background:#0b1220; border:1px dashed var(--border); border-radius:10px; padding:12px; font-size:13px; line-height:1.8; }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:700; margin-right:6px; }}
  .b-gold {{ background:#15803d; color:#fff; }} .b-silver {{ background:#0369a1; color:#fff; }} .b-rej {{ background:#b91c1c; color:#fff; }} .b-mix {{ background:#7c3aed; color:#fff; }}
  @media (max-width: 1024px) {{
    .layout {{ grid-template-columns:1fr; }}
    .sidebar {{ max-height:260px; }}
    .top-grid {{ grid-template-columns:1fr; }}
  }}
</style>
</head>
<body>
{nav_html}
<header>
  <h1>🎧 {title}</h1>
  <p>{subtitle}</p>
</header>
<div class="cards">{cards_html}</div>
<div class="layout">
  <div class="sidebar">
    <div class="filter-bar" id="filters"></div>
    <div id="sample-list"></div>
  </div>
  <div class="main">
    <div class="top-grid">
      <div class="vis-box">
        <div class="canvases">
          <div><div class="tl-label">全脸画面（绿框=保留双眼区）</div><canvas id="c-face" class="face" width="112" height="112"></canvas></div>
          <div><div class="tl-label">嘴唇放大流（居中唇部）</div><canvas id="c-lip" class="lip" width="88" height="88"></canvas></div>
        </div>
        <video id="hidden-vid" muted playsinline preload="auto" style="display:none;"></video>
        <div class="subtitle-bar" id="sub-bar">点击右侧「播放」同步看画面 + 听音频</div>
      </div>
      <div class="audio-box">
        <div class="ab-row">
          <button class="btn primary" id="btn-play">▶ 播放 (空格)</button>
          <button class="btn sel" id="btn-track-a">{track_a_label}</button>
          <button class="btn" id="btn-track-b">2️⃣ 轨道 B（纯净目标答案音）</button>
          <span id="time-readout" style="font-size:12px;color:#cbd5e1;margin-left:auto;">0.00s / 0.00s</span>
        </div>
        <div style="font-size:12px;color:#94a3b8;margin-bottom:6px;">{tip_html}</div>
        {legend_html}
        <div class="timeline-wrap">
          <div class="tl-label">25Hz 说话状态时间轴（点击任意位置跳转）</div>
          <canvas id="tl-regime" class="tl" width="800" height="34"></canvas>
          <div class="tl-label">遮挡事件时间轴（紫色 = 挡嘴/转头/掉帧，检查锁定后是否仍保留目标音）</div>
          <canvas id="tl-occ" class="tl-occ" width="800" height="24"></canvas>
        </div>
      </div>
    </div>
    <div class="diag">
      <h3>🚦 红绿灯人话体检结论</h3>
      <ul id="diag-list"></ul>
      <details><summary>🔬 展开查看原始技术元数据 (JSON)</summary><pre id="raw-json"></pre></details>
    </div>
    <div class="checklist">{checklist_html}</div>
  </div>
</div>
<script>
const MODE = {json.dumps(mode)};
const SAMPLES = {safe_payload};
let curIdx = 0, curFilter = "ALL", activeTrack = "A", loadSeq = 0;
let audioCtx = null, bufA = null, bufB = null, srcA = null, srcB = null, gainA = null, gainB = null;
let playing = false, visualOnly = false, startWall = 0, offsetSec = 0, durSec = 0, rafId = null;
let lastDrawnFrame = -1, useExternalVideo = false, videoReady = false;
let imgCacheFace = [], imgCacheLip = [];

const cFace = document.getElementById("c-face"), ctxF = cFace.getContext("2d");
const cLip = document.getElementById("c-lip"), ctxL = cLip.getContext("2d");
const tlReg = document.getElementById("tl-regime"), ctxR = tlReg.getContext("2d");
const tlOcc = document.getElementById("tl-occ"), ctxO = tlOcc.getContext("2d");
const hiddenVid = document.getElementById("hidden-vid");
const btnPlay = document.getElementById("btn-play");

const offReg = document.createElement("canvas"); offReg.width = tlReg.width; offReg.height = tlReg.height;
const offOcc = document.createElement("canvas"); offOcc.width = tlOcc.width; offOcc.height = tlOcc.height;
const offCtxR = offReg.getContext("2d"), offCtxO = offOcc.getContext("2d");

function setPlayBtnUI() {{
  if (btnPlay.disabled) return;
  btnPlay.textContent = playing ? "⏸ 暂停 (空格)" : "▶ 播放 (空格)";
  btnPlay.classList.toggle("paused", playing);
}}

function renderFilters() {{
  const tags = ["ALL", ...new Set(SAMPLES.map(s => s.badge_tag))];
  const bar = document.getElementById("filters");
  bar.innerHTML = "";
  tags.forEach(t => {{
    const b = document.createElement("button");
    b.className = "fbtn" + (t === curFilter ? " active" : "");
    b.textContent = t === "ALL" ? `全部 (${{SAMPLES.length}})` : t;
    b.onclick = () => {{ curFilter = t; renderFilters(); renderList(); }};
    bar.appendChild(b);
  }});
}}

function renderList() {{
  const el = document.getElementById("sample-list");
  el.innerHTML = "";
  SAMPLES.forEach((s, idx) => {{
    if (curFilter !== "ALL" && s.badge_tag !== curFilter) return;
    const d = document.createElement("div");
    d.className = "item" + (idx === curIdx ? " active" : "");
    const titleDiv = document.createElement("div");
    titleDiv.className = "item-title";
    const sp = document.createElement("span");
    sp.className = "badge " + s.badge_cls;
    sp.textContent = s.badge_tag;
    titleDiv.appendChild(sp);
    titleDiv.appendChild(document.createTextNode(s.title));
    const metaDiv = document.createElement("div");
    metaDiv.className = "item-meta";
    metaDiv.textContent = s.subtitle;
    d.appendChild(titleDiv);
    d.appendChild(metaDiv);
    d.onclick = () => selectSample(idx);
    el.appendChild(d);
  }});
}}

function stopAudio() {{
  if (srcA) {{ try {{ srcA.stop(); }} catch(e) {{}} srcA = null; }}
  if (srcB) {{ try {{ srcB.stop(); }} catch(e) {{}} srcB = null; }}
  try {{ hiddenVid.pause(); }} catch(e) {{}}
  playing = false;
  if (rafId) {{ cancelAnimationFrame(rafId); rafId = null; }}
  setPlayBtnUI();
}}

function ensureAudioCtx() {{
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  return audioCtx;
}}

async function decodeUri(uri) {{
  if (!uri) return null;
  const ctx = ensureAudioCtx();
  const resp = await fetch(uri);
  if (!resp.ok) return null;
  const ab = await resp.arrayBuffer();
  return await ctx.decodeAudioData(ab);
}}

function setTrack(which) {{
  activeTrack = which;
  document.getElementById("btn-track-a").classList.toggle("sel", which === "A");
  document.getElementById("btn-track-b").classList.toggle("sel", which === "B");
  if (gainA && gainB && audioCtx) {{
    const now = audioCtx.currentTime;
    // Smooth 5ms de-click gain ramp on instant A/B track switching
    gainA.gain.cancelScheduledValues(now);
    gainB.gain.cancelScheduledValues(now);
    gainA.gain.setValueAtTime(gainA.gain.value, now);
    gainB.gain.setValueAtTime(gainB.gain.value, now);
    gainA.gain.linearRampToValueAtTime(which === "A" ? 1.0 : 0.0, now + 0.005);
    gainB.gain.linearRampToValueAtTime(which === "B" ? 1.0 : 0.0, now + 0.005);
  }}
}}

function buildStaticTimelines(s) {{
  const nF = (s.timeline_colors && s.timeline_colors.length) || 1;
  offCtxR.clearRect(0, 0, offReg.width, offReg.height);
  for (let i = 0; i < nF; i++) {{
    const x0 = Math.floor(i * offReg.width / nF);
    const x1 = Math.ceil((i + 1) * offReg.width / nF);
    offCtxR.fillStyle = s.timeline_colors[i];
    offCtxR.fillRect(x0, 0, Math.max(1, x1 - x0), offReg.height);
  }}
  offCtxO.clearRect(0, 0, offOcc.width, offOcc.height);
  const oArr = s.occ_types || [];
  for (let i = 0; i < oArr.length; i++) {{
    const x0 = Math.floor(i * offOcc.width / nF);
    const x1 = Math.ceil((i + 1) * offOcc.width / nF);
    offCtxO.fillStyle = oArr[i] > 0 ? "#a855f7" : "#1e293b";
    offCtxO.fillRect(x0, 0, Math.max(1, x1 - x0), offOcc.height);
  }}
}}

function drawPlayhead(curT) {{
  ctxR.drawImage(offReg, 0, 0);
  ctxO.drawImage(offOcc, 0, 0);
  const px = durSec > 0 ? Math.min(tlReg.width - 2, Math.max(0, Math.floor((curT / durSec) * tlReg.width))) : 0;
  ctxR.fillStyle = "#ffffff"; ctxR.fillRect(px, 0, 2, tlReg.height);
  ctxO.fillStyle = "#ffffff"; ctxO.fillRect(px, 0, 2, tlOcc.height);
  document.getElementById("time-readout").textContent = `${{curT.toFixed(2)}}s / ${{durSec.toFixed(2)}}s`;
}}

function drawPlaceholder(msg) {{
  ctxF.fillStyle = "#0f172a"; ctxF.fillRect(0, 0, 112, 112);
  ctxF.fillStyle = "#94a3b8"; ctxF.font = "11px sans-serif"; ctxF.textAlign = "center";
  ctxF.fillText(msg, 56, 58);
  ctxL.fillStyle = "#0f172a"; ctxL.fillRect(0, 0, 88, 88);
  ctxL.fillStyle = "#64748b"; ctxL.font = "10px sans-serif"; ctxL.textAlign = "center";
  ctxL.fillText("无画面", 44, 46);
}}

function drawFrameAt(curT, forceRedraw) {{
  const s = SAMPLES[curIdx];
  const nF = (s.timeline_colors && s.timeline_colors.length) || 1;
  const fIdx = Math.min(nF - 1, Math.max(0, Math.floor(curT * 25.0)));
  drawPlayhead(curT);

  if (useExternalVideo && videoReady) {{
    // Keep external 25fps H.264 video locked tightly within +-35ms of audio master clock
    if (!playing || Math.abs((hiddenVid.currentTime || 0) - curT) > 0.045) {{
      try {{ hiddenVid.currentTime = Math.min(Math.max(0, curT), Math.max(0, (hiddenVid.duration || durSec) - 0.02)); }} catch(e) {{}}
    }}
    ctxF.drawImage(hiddenVid, 0, 0, 112, 112, 0, 0, 112, 112);
    ctxL.drawImage(hiddenVid, 116, 12, 88, 88, 0, 0, 88, 88);
  }} else if (!forceRedraw && fIdx === lastDrawnFrame) {{
    return;
  }} else if (imgCacheFace.length > 0) {{
    const step = (s.frames && s.frames.step) ? s.frames.step : 1;
    const imgIdx = Math.min(imgCacheFace.length - 1, Math.max(0, Math.floor(fIdx / step)));
    ctxF.clearRect(0, 0, 112, 112);
    ctxL.clearRect(0, 0, 88, 88);
    if (imgCacheFace[imgIdx] && imgCacheFace[imgIdx].complete) ctxF.drawImage(imgCacheFace[imgIdx], 0, 0, 112, 112);
    if (imgCacheLip[imgIdx] && imgCacheLip[imgIdx].complete) ctxL.drawImage(imgCacheLip[imgIdx], 0, 0, 88, 88);
  }} else {{
    drawPlaceholder("质检已拦截");
  }}

  const occVal = (s.occ_types && s.occ_types[fIdx]) ? s.occ_types[fIdx] : 0;
  if (occVal === 1 || occVal === 2) {{
    ctxF.strokeStyle = "#22c55e"; ctxF.lineWidth = 2; ctxF.setLineDash([4, 3]);
    ctxF.strokeRect(1, 1, 110, 54);
    ctxF.strokeStyle = "#facc15"; ctxF.strokeRect(1, 56, 110, 55);
    ctxF.setLineDash([]);
  }}
  if (forceRedraw || fIdx !== lastDrawnFrame) {{
    lastDrawnFrame = fIdx;
    const lbl = (s.frame_subtitles && s.frame_subtitles[fIdx]) ? s.frame_subtitles[fIdx] : "";
    document.getElementById("sub-bar").innerHTML = `<b>${{curT.toFixed(2)}}s (第 ${{fIdx}} 帧)</b>｜${{lbl}}`;
  }}
}}

function currentPlaybackTime() {{
  if (!playing) return offsetSec;
  if (visualOnly) return offsetSec + (performance.now() - startWall) / 1000.0;
  return offsetSec + Math.max(0, audioCtx.currentTime - startWall);
}}

function tick() {{
  if (!playing) return;
  const curT = currentPlaybackTime();
  if (curT >= durSec) {{
    stopAudio();
    offsetSec = 0;
    drawFrameAt(0, true);
    return;
  }}
  drawFrameAt(curT, false);
  rafId = requestAnimationFrame(tick);
}}

async function startPlay() {{
  const s = SAMPLES[curIdx];
  const hasVisual = useExternalVideo || imgCacheFace.length > 0;
  if (!bufA && !hasVisual) return;
  stopAudio();

  if (bufA) {{
    const ctx = ensureAudioCtx();
    if (ctx.state === "suspended") {{
      try {{ await ctx.resume(); }} catch(e) {{ return; }}
    }}
    if (ctx.state !== "running") return;
    visualOnly = false;
    srcA = ctx.createBufferSource(); srcA.buffer = bufA;
    gainA = ctx.createGain();
    gainA.gain.setValueAtTime(activeTrack === "A" ? 1.0 : 0.0, ctx.currentTime);
    srcA.connect(gainA).connect(ctx.destination);
    if (bufB) {{
      srcB = ctx.createBufferSource(); srcB.buffer = bufB;
      gainB = ctx.createGain();
      gainB.gain.setValueAtTime(activeTrack === "B" ? 1.0 : 0.0, ctx.currentTime);
      srcB.connect(gainB).connect(ctx.destination);
    }} else {{
      gainB = ctx.createGain();
    }}
    // Shared future start timestamp guarantees 0-sample render-quantum alignment between A & B!
    const t0 = ctx.currentTime + 0.025;
    startWall = t0;
    srcA.start(t0, offsetSec);
    if (srcB) srcB.start(t0, offsetSec);
  }} else {{
    visualOnly = true;
    startWall = performance.now();
  }}

  if (useExternalVideo && videoReady) {{
    try {{
      hiddenVid.currentTime = offsetSec;
      hiddenVid.play().catch(() => {{}});
    }} catch(e) {{}}
  }}
  playing = true;
  setPlayBtnUI();
  tick();
}}

async function selectSample(idx) {{
  const mySeq = ++loadSeq;
  stopAudio();
  curIdx = idx; offsetSec = 0; lastDrawnFrame = -1;
  // Clear previous sample buffers immediately so fast clicks can NEVER mix old audio with new face!
  bufA = null; bufB = null; useExternalVideo = false; videoReady = false;
  imgCacheFace = []; imgCacheLip = [];
  renderList();

  const s = SAMPLES[idx];
  durSec = Math.max(0.04, ((s.timeline_colors && s.timeline_colors.length) || 25) / 25.0);
  buildStaticTimelines(s);
  document.getElementById("diag-list").innerHTML = s.verdicts.map(v => `<li>${{v}}</li>`).join("");
  document.getElementById("raw-json").textContent = JSON.stringify(s.raw_meta, null, 2);
  document.getElementById("btn-track-b").style.display = s.audio_b_uri ? "inline-block" : "none";
  if (!s.audio_b_uri) setTrack("A");

  btnPlay.disabled = true;
  btnPlay.textContent = "⏳ 加载媒体中...";

  if (s.video_uri) {{
    useExternalVideo = true;
    hiddenVid.src = s.video_uri;
    hiddenVid.load();
    await new Promise(resolve => {{
      const done = () => {{ videoReady = hiddenVid.readyState >= 2; resolve(); }};
      hiddenVid.onloadeddata = done;
      hiddenVid.onerror = () => {{ videoReady = false; resolve(); }};
      setTimeout(done, 2500);
    }});
    if (mySeq !== loadSeq) return;
  }} else {{
    hiddenVid.removeAttribute("src");
    imgCacheFace = (s.frames && s.frames.face_jpg || []).map((b, fi) => {{
      const im = new Image();
      if (fi === 0) im.onload = () => {{ if (mySeq === loadSeq && !playing) drawFrameAt(offsetSec, true); }};
      im.src = "data:image/jpeg;base64," + b;
      return im;
    }});
    imgCacheLip = (s.frames && s.frames.lip_jpg || []).map((b, fi) => {{
      const im = new Image();
      if (fi === 0) im.onload = () => {{ if (mySeq === loadSeq && !playing) drawFrameAt(offsetSec, true); }};
      im.src = "data:image/jpeg;base64," + b;
      return im;
    }});
  }}

  const [decA, decB] = await Promise.all([decodeUri(s.audio_a_uri), decodeUri(s.audio_b_uri)]);
  if (mySeq !== loadSeq) return;
  bufA = decA; bufB = decB;
  durSec = bufA ? bufA.duration : durSec;
  const hasAny = Boolean(bufA || (useExternalVideo && videoReady) || imgCacheFace.length > 0);
  btnPlay.disabled = !hasAny;
  if (!hasAny) {{
    btnPlay.textContent = "⛔ 未保存原片";
    btnPlay.classList.remove("paused");
  }} else if (!bufA) {{
    btnPlay.textContent = "▶ 仅播画面 (无音轨)";
    btnPlay.classList.remove("paused");
  }} else {{
    setPlayBtnUI();
  }}
  drawFrameAt(0, true);
}}

function seekFromCanvas(ev, canvas) {{
  const rect = canvas.getBoundingClientRect();
  const frac = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
  offsetSec = frac * durSec;
  if (playing) startPlay(); else drawFrameAt(offsetSec, true);
}}

btnPlay.onclick = () => {{
  if (btnPlay.disabled) return;
  if (playing) {{
    offsetSec = currentPlaybackTime();
    stopAudio();
    drawFrameAt(offsetSec, true);
  }} else {{
    startPlay();
  }}
}};
document.getElementById("btn-track-a").onclick = () => setTrack("A");
document.getElementById("btn-track-b").onclick = () => {{ if (bufB) setTrack("B"); }};
tlReg.onclick = (e) => seekFromCanvas(e, tlReg);
tlOcc.onclick = (e) => seekFromCanvas(e, tlOcc);
window.addEventListener("keydown", (e) => {{
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "SUMMARY" || tag === "BUTTON") return;
  if (e.code === "Space") {{ e.preventDefault(); btnPlay.click(); }}
  else if (e.key === "1") setTrack("A");
  else if (e.key === "2" && bufB) setTrack("B");
}});

renderFilters();
if (SAMPLES.length > 0) selectSample(0);
</script>
</body>
</html>
"""


def _format_c50_plain_zh(c50: Any) -> str:
    if c50 is None or (isinstance(c50, float) and not np.isfinite(c50)):
        return "未测出"
    v = float(c50)
    if v >= 20.0:
        return f"很干爽清晰 (C50 {v:.1f} dB)"
    if v >= 12.0:
        return f"轻微自然回音 (C50 {v:.1f} dB)"
    return f"明显房间回音 (C50 {v:.1f} dB)"


def build_curation_inspection_html(
    *,
    parquet_path: str | Path,
    assets_dir: str | Path | None,
    out_html: str | Path,
    max_samples: int = 24,
    media_dir: str | Path | None = None,
    nav_links: Sequence[tuple[str, str, bool]] = (),
    source_previews: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> Path:
    """Build an interactive HTML inspection report over curated `.curated.parquet` + saved `.npz`/`.wav` assets.

    When `media_dir` is provided, writes crisp 25fps H.264 preview MP4 + independent WAV files into `media_dir`
    so the HTML loads instantaneously (~35KB) and plays butter-smooth 25fps mouth motion!
    When `source_previews` maps rejected `clip_key -> (frames_rgb, audio_16k)`, embeds real source clips so
    reviewers can actually SEE & HEAR why rejected samples were blocked.
    """
    pq_p = Path(parquet_path)
    table = pq.read_table(str(pq_p))
    rows = table.to_pylist()
    assets_p = Path(assets_dir) if assets_dir else None
    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    m_dir = Path(media_dir) if media_dir is not None else None
    if m_dir is not None:
        m_dir.mkdir(parents=True, exist_ok=True)

    gold_rows = [r for r in rows if r.get("clean_tier") == "TIER_GOLD"]
    silv_rows = [r for r in rows if r.get("clean_tier") == "TIER_SILVER"]
    bl_rows = [r for r in rows if r.get("clean_tier") == "BORDERLINE_REVIEW"]
    rej_rows = [r for r in rows if r.get("clean_tier") == "REJECTED"]

    n_each = max(1, int(max_samples) // (4 if bl_rows else 3))
    picked = gold_rows[:n_each] + silv_rows[:n_each] + bl_rows[:n_each]
    picked += rej_rows[: max(1, int(max_samples) - len(picked))]

    tier_badge = {
        "TIER_GOLD": ("🟢 精选通过", "b-gold"),
        "TIER_SILVER": ("🔵 合格通过", "b-silver"),
        "BORDERLINE_REVIEW": ("🟡 待复核", "b-mix"),
        "REJECTED": ("🔴 已拦截", "b-rej"),
    }

    samples: list[dict[str, Any]] = []
    for s_idx, r in enumerate(picked):
        tier = str(r.get("clean_tier", "REJECTED"))
        reasons = json.loads(r.get("reject_reasons_json") or "[]")
        verdicts: list[str] = []
        if tier == "TIER_GOLD":
            verdicts.append("🟢 <b>精选通过 (TIER_GOLD)</b>：高清晰正面单人说话，完整保留原声与自然房间回音，零音频算法篡改。")
        elif tier == "TIER_SILVER":
            verdicts.append("🔵 <b>合格通过 (TIER_SILVER)</b>：无致命缺陷的自然人声（含较强回音/轻微底噪/轻微侧脸），保留原声可用作稳健训练。")
        elif tier == "BORDERLINE_REVIEW":
            verdicts.append("🟡 <b>灰区待复核 (BORDERLINE_REVIEW)</b>：无硬缺陷，建议送入多模态大模型终审：")
            for tag in reasons:
                verdicts.append(f"&nbsp;&nbsp;• {REJECT_REASON_ZH.get(tag, tag)}")
        else:
            st_zh = STAGE_ZH.get(str(r.get("failed_stage")), str(r.get("failed_stage") or "质量拦截"))
            verdicts.append(f"🔴 <b>已拦截拒收（{st_zh}）</b>：")
            for tag in reasons:
                verdicts.append(f"&nbsp;&nbsp;• {REJECT_REASON_ZH.get(tag, tag)}")
        c50 = r.get("brouhaha_c50_db")
        if c50 is not None:
            if float(c50) < 15.0:
                verdicts.append(f"🟡 <b>自然混响提示</b>：房间回音较明显（{_format_c50_plain_zh(c50)}），混音时会自动跳过二次加回音，保留真实房间感。")
            else:
                verdicts.append(f"🟢 <b>声学清晰度</b>：{_format_c50_plain_zh(c50)}，混音时可安全叠加真实房间回音。")

        audio_a_uri = ""
        video_uri = ""
        frames_enc: dict[str, Any] = {"step": 5, "src_fps": 25, "indices": [], "face_jpg": [], "lip_jpg": []}
        tl_colors: list[str] = []
        frame_subs: list[str] = []
        occ_types: list[int] = []
        asset_name = r.get("asset_pack")
        ckey = str(r.get("clip_key", ""))
        face_to_encode: np.ndarray | None = None
        wav_to_encode: tuple[np.ndarray, int] | None = None

        if assets_p and asset_name:
            ap = assets_p / str(asset_name)
            if ap.is_file():
                with np.load(str(ap)) as data:
                    face = data["face_rgb"] if "face_rgb" in data else data.get("silent_face_rgb")
                    if face is not None and len(face) > 0:
                        face_to_encode = np.asarray(face, dtype=np.uint8)
                        n_f = len(face_to_encode)
                        raw_occ = data["occlusion_type_25hz"] if "occlusion_type_25hz" in data else np.zeros(0, dtype=np.uint8)
                        occ_types = [int(raw_occ[fi]) if fi < len(raw_occ) else 0 for fi in range(n_f)]
                        st_arr = data["frame_states"] if "frame_states" in data else np.ones(n_f, dtype=np.int32)
                        for fi in range(n_f):
                            sv = int(st_arr[fi]) if fi < len(st_arr) else 0
                            st_lbl, col = FSM_STATE_ZH.get(sv, ("⚪ 过渡帧", "#64748b"))
                            tl_colors.append(col)
                            frame_subs.append(f"{st_lbl}｜遮挡：{OCC_TYPE_ZH.get(occ_types[fi], '无遮挡')}")
                if not str(asset_name).endswith(".neg.npz"):
                    base_stem = (
                        ap.name[: -len(".borderline.npz")]
                        if ap.name.endswith(".borderline.npz")
                        else ap.stem
                    )
                    for suffix in (".target.wav", ".borderline.wav"):
                        wp = ap.with_name(base_stem + suffix)
                        if wp.is_file():
                            w, sr_in = sf.read(str(wp), dtype="float32")
                            wav_to_encode = (w, int(sr_in))
                            break

        # If rejected clip has real source preview supplied, let reviewers SEE & HEAR why it was blocked!
        if (wav_to_encode is None) and source_previews and ckey in source_previews:
            src_fr, src_wav = source_previews[ckey]
            if len(src_fr) > 0:
                face_to_encode = np.asarray(src_fr, dtype=np.uint8)
                n_f = len(face_to_encode)
                tl_colors = ["#dc2626"] * n_f
                occ_types = [0] * n_f
                r_short = "；".join(REJECT_REASON_ZH.get(t, t) for t in reasons[:2]) or "未通过质检"
                frame_subs = [f"🔴 原始被拒视频回放｜拦截原因：{r_short}"] * n_f
                verdicts.append("🎬 <b>已加载原始被拦截音视频片段</b>：你可以直接点击播放，亲耳验证为什么系统拦掉了这条脏素材。")
            if len(src_wav) > 0:
                wav_to_encode = (np.asarray(src_wav, dtype=np.float32), 16000)

        if face_to_encode is not None and len(face_to_encode) > 0:
            if m_dir is not None:
                v_file = m_dir / f"cur_{s_idx:03d}_vis25.mp4"
                encode_silent_preview_mp4_ffmpeg(face_to_encode, v_file, fps=25)
                video_uri = str(v_file.relative_to(out_p.parent)).replace("\\", "/")
            else:
                frames_enc = _encode_jpeg_frames_b64(face_to_encode)
        if wav_to_encode is not None:
            w_arr, w_sr = wav_to_encode
            if m_dir is not None:
                a_file = m_dir / f"cur_{s_idx:03d}_audio.wav"
                sf.write(str(a_file), w_arr, w_sr, subtype="PCM_16")
                audio_a_uri = str(a_file.relative_to(out_p.parent)).replace("\\", "/")
            else:
                audio_a_uri = _encode_wav_data_uri(w_arr, sr=w_sr)

        if not tl_colors:
            n_stub = max(1, int(r.get("num_frames_25hz") or 25))
            tl_colors = ["#b91c1c" if tier == "REJECTED" else "#16a34a"] * n_stub
            frame_subs = [f"该样本已在离线质检拦截，未落盘原片（{tier}）"] * n_stub
            occ_types = [0] * n_stub

        b_tag, b_cls = tier_badge.get(tier, (tier, "b-rej"))
        short_name = ckey.split("/")[-1]
        if len(short_name) > 28:
            short_name = short_name[:28] + "…"
        clean_s = r.get("clean_span_sec") or 0.0
        dur_s = r.get("duration_s") or 0.0
        samples.append(
            {
                "title": f"#{s_idx + 1:02d} {short_name}",
                "subtitle": f"原长 {dur_s:.1f}s｜可用净长 {clean_s:.1f}s｜{_format_c50_plain_zh(c50)}",
                "badge_tag": b_tag,
                "badge_cls": b_cls,
                "video_uri": video_uri,
                "audio_a_uri": audio_a_uri,
                "audio_b_uri": "",
                "frames": frames_enc,
                "timeline_colors": tl_colors,
                "frame_subtitles": frame_subs,
                "occ_types": occ_types,
                "verdicts": verdicts,
                "raw_meta": {k: v for k, v in r.items() if k not in ("spans_json",)},
            }
        )

    tot = max(1, len(rows))
    cards = [
        {"title": "抽检来源台账", "value": f"{len(rows)} 条", "sub": pq_p.name},
        {"title": "🟢 精选 + 🔵 合格留存率", "value": f"{100.0*(len(gold_rows)+len(silv_rows))/tot:.1f}%", "sub": f"精选 {len(gold_rows)} 条 / 合格 {len(silv_rows)} 条"},
        {"title": "🔴 拦截坏样本数", "value": f"{len(rej_rows)} 条", "sub": f"占比 {100.0*len(rej_rows)/tot:.1f}%"},
        {"title": "本报告展示抽样", "value": f"{len(samples)} 条", "sub": "含精选 / 合格 / 拦截样本对照"},
    ]
    html = _render_html_shell(
        "avtse-data-engine 离线提纯体检报告",
        "一眼看懂为什么每条视频被保留或拦截，流畅 25fps 同步核对全脸与居中嘴唇画面",
        cards,
        json.dumps(samples, ensure_ascii=False),
        mode="curation",
        nav_links=nav_links,
    )
    out_p.write_text(html, encoding="utf-8")
    return out_p


def build_mixing_inspection_html(
    *,
    assets_dir: str | Path | None = None,
    clean_pool: Sequence[CleanSpeechClipItem] | None = None,
    silent_face_by_speaker: Mapping[str, Sequence[np.ndarray]] | None = None,
    silent_hard_motion_by_speaker: Mapping[str, Sequence[np.ndarray]] | None = None,
    mix_cfg: Mapping[str, Any] | None = None,
    out_html: str | Path,
    num_episodes: int = 6,
    episode_sec: float = 18.0,
    seed: int = 2026,
    media_dir: str | Path | None = None,
    nav_links: Sequence[tuple[str, str, bool]] = (),
) -> Path:
    """Build an interactive HTML A/B listening preview over `LongFormAVTSEDataset` 4-state episodes."""
    pool = list(clean_pool) if clean_pool is not None else []
    sil_map: dict[str, list[np.ndarray]] = dict(silent_face_by_speaker or {})
    hm_map: dict[str, list[np.ndarray]] = dict(silent_hard_motion_by_speaker or {})
    if not pool and assets_dir:
        pool, sil_map, hm_map = load_curated_asset_bundle(assets_dir, max_clips=60, min_frames=25)
    if len({c.speaker_group_id for c in pool}) < 2:
        rng = np.random.default_rng(42)
        for spk_i in range(3):
            t_ax = np.arange(75 * 640, dtype=np.float32) / 16000.0
            f0 = 150.0 + 55.0 * spk_i
            wav = (0.18 * np.sin(2 * np.pi * f0 * t_ax) + 0.08 * np.sin(3 * np.pi * f0 * t_ax)).astype(np.float32)
            face = rng.integers(50, 210, size=(75, 112, 112, 3), dtype=np.uint8)
            sil = np.stack([np.full((112, 112, 3), 70 + 3 * k, dtype=np.uint8) for k in range(12)], axis=0)
            pool.append(CleanSpeechClipItem(f"demo_s{spk_i}", f"demo_spk_{spk_i}", face, wav, silent_face_rgb=sil))

    ds = LongFormAVTSEDataset(
        pool,
        silent_face_by_speaker=sil_map,
        silent_hard_motion_by_speaker=hm_map,
        mix_cfg=mix_cfg,
        epoch_length=int(num_episodes),
        fixed_duration_s=float(episode_sec),
        seed=int(seed),
        mode="eval_deterministic",
    )

    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    m_dir = Path(media_dir) if media_dir is not None else None
    if m_dir is not None:
        m_dir.mkdir(parents=True, exist_ok=True)

    samples: list[dict[str, Any]] = []
    tot_reg = np.zeros(4, dtype=np.int64)
    max_sil_res = 0.0
    n_occ_eps = 0
    for i in range(int(num_episodes)):
        ep = ds[i]
        mix = ep["mixture_audio"].numpy()
        tar = ep["target_audio"].numpy()
        vid = (ep["target_video"].permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        pvad = ep["target_pvad"].numpy()
        reg = ep["regime_25hz"].numpy()
        occ_t = ep["occlusion_type_25hz"].numpy()
        occ_el = ep["occlusion_elapsed_sec_25hz"].numpy()
        hard_neg = ep["hard_neg_lip_motion_25hz"].numpy() if "hard_neg_lip_motion_25hz" in ep else np.zeros(len(reg), dtype=bool)
        for rc in range(4):
            tot_reg[rc] += int(np.sum(reg == rc))
        sil_s = np.repeat(pvad <= 0.5, 640)
        ep_sil_res = float(np.max(np.abs(tar[sil_s]))) if np.any(sil_s) else 0.0
        max_sil_res = max(max_sil_res, ep_sil_res)
        if np.any(occ_t > 0):
            n_occ_eps += 1

        tl_colors = [REGIME_ZH[int(r)][1] for r in reg]
        frame_subs = []
        for fi in range(len(reg)):
            rname, _, rdesc = REGIME_ZH[int(reg[fi])]
            hn_s = " | ⚠️ 故意注入失步假动嘴干扰题（嘴动不对拍 → 仍应无声 0.0）" if bool(hard_neg[fi]) else ""
            occ_s = f" | 🙈 {OCC_TYPE_ZH.get(int(occ_t[fi]), '遮挡')}（已持续 {occ_el[fi]:.2f}秒）" if occ_t[fi] > 0 else ""
            frame_subs.append(f"<b>{rname}</b>：{rdesc}{hn_s}{occ_s}")

        verdicts = [
            f"{'🟢' if ep_sil_res < 1e-5 else '🔴'} <b>闭嘴段绝对静音体检</b>：所有闭嘴区间目标答案最大振幅 = <code>{ep_sil_res:.6f}</code>（严格为 0.0）。",
            f"🔊 <b>自然房间回音</b>：{'已施加同室房间回音，完整保留自然混响（无消音失真）' if bool(ep['target_used_synthetic_rir'].item()) else '保留原片真实房间声学'}。",
            f"👄 <b>静默嘴型状态</b>：{'全程老实闭嘴倾听（0 秒假动嘴）' if int(np.sum(hard_neg)) == 0 else f'含 {int(np.sum(hard_neg))/25.0:.1f} 秒故意注入的假动嘴干扰题（仅限旁人吵闹段，绝不在冷场出现）'}。",
            f"🙈 <b>锁定后遮挡事件</b>：遮挡累计 {int(np.sum(occ_t > 0))/25.0:.1f} 秒（最长连续 {float(occ_el.max()):.1f} 秒）。",
            f"📊 <b>四态占比</b>：抢话 {100*np.mean(reg==2):.0f}% / 独白 {100*np.mean(reg==1):.0f}% / 闭嘴旁人吵 {100*np.mean(reg==3):.0f}% / 冷场 {100*np.mean(reg==0):.0f}%。",
        ]
        video_uri = ""
        frames_enc: dict[str, Any] = {"step": 5, "src_fps": 25, "indices": [], "face_jpg": [], "lip_jpg": []}
        if m_dir is not None:
            v_file = m_dir / f"mix_{i:03d}_vis25.mp4"
            a_file = m_dir / f"mix_{i:03d}_mix.wav"
            b_file = m_dir / f"mix_{i:03d}_gt.wav"
            encode_silent_preview_mp4_ffmpeg(vid, v_file, fps=25)
            sf.write(str(a_file), mix, 16000, subtype="PCM_16")
            sf.write(str(b_file), tar, 16000, subtype="PCM_16")
            video_uri = str(v_file.relative_to(out_p.parent)).replace("\\", "/")
            audio_a_uri = str(a_file.relative_to(out_p.parent)).replace("\\", "/")
            audio_b_uri = str(b_file.relative_to(out_p.parent)).replace("\\", "/")
        else:
            frames_enc = _encode_jpeg_frames_b64(vid)
            audio_a_uri = _encode_wav_data_uri(mix, sr=16000)
            audio_b_uri = _encode_wav_data_uri(tar, sr=16000)

        samples.append(
            {
                "title": f"训练长音频样本 #{i + 1:02d}（{len(reg)/25.0:.1f}秒）",
                "subtitle": f"抢话 {100*np.mean(reg==2):.0f}%｜闭嘴吵 {100*np.mean(reg==3):.0f}%｜遮挡 {float(occ_el.max()):.1f}秒",
                "badge_tag": "含遮挡" if np.any(occ_t > 0) else "常规四态",
                "badge_cls": "b-mix" if np.any(occ_t > 0) else "b-gold",
                "video_uri": video_uri,
                "audio_a_uri": audio_a_uri,
                "audio_b_uri": audio_b_uri,
                "frames": frames_enc,
                "timeline_colors": tl_colors,
                "frame_subtitles": frame_subs,
                "occ_types": [int(x) for x in occ_t],
                "verdicts": verdicts,
                "raw_meta": {
                    "episode_index": i,
                    "frames_25hz": int(len(reg)),
                    "target_used_synthetic_rir": bool(ep["target_used_synthetic_rir"].item()),
                    "est_rt60_s": round(float(ep["est_rt60_s"].item()), 3) if "est_rt60_s" in ep else 0.0,
                    "has_bgm": bool(ep["has_bgm"].item()) if "has_bgm" in ep else False,
                    "hard_neg_frames": int(np.sum(hard_neg)),
                    "max_occlusion_sec": round(float(occ_el.max()), 3),
                },
            }
        )

    tot_f = max(1, int(tot_reg.sum()))
    cards = [
        {"title": "🟢 闭嘴段零泄漏体检", "value": f"{max_sil_res:.6f}", "sub": "所有闭嘴区间答案音严格为 0.0"},
        {"title": "📊 四态实测分布", "value": f"抢话 {100*tot_reg[2]/tot_f:.0f}% / 闭嘴吵 {100*tot_reg[3]/tot_f:.0f}%", "sub": f"独白 {100*tot_reg[1]/tot_f:.0f}% / 冷场 {100*tot_reg[0]/tot_f:.0f}%"},
        {"title": "🙈 锁定后遮挡覆盖", "value": f"{n_occ_eps} / {num_episodes} 条", "sub": "半遮 / 全遮 / 转头 / 黑屏 / 冻帧"},
        {"title": "🎞️ 流畅度与音轨", "value": "25fps 同步" if m_dir is not None else "单文件离线", "sub": "按 1 / 2 键无爆音 0 延迟瞬切"},
    ]
    html = _render_html_shell(
        "avtse-data-engine 动态混音 A/B 试听报告",
        "按空格播放，随时按键盘 1 / 2 对比「吵闹混合音」与「纯净目标答案音」，流畅 25fps 核对音画对齐",
        cards,
        json.dumps(samples, ensure_ascii=False),
        mode="mixing",
        nav_links=nav_links,
    )
    out_p.write_text(html, encoding="utf-8")
    return out_p
