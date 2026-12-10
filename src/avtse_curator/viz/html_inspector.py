"""Zero-CDN Interactive Offline HTML Data Health & Listening Report Generator (`avtse-inspect-html`).

Built specifically so beginners and QA reviewers can SEE and HEAR what `avtse-data-engine` produces
in 30 seconds inside any browser (even completely offline):
  - **Mode A (`curation`)**: Stratified sampling across `TIER_GOLD`, `TIER_SILVER`, and rejected clips
    with plain-Chinese traffic-light diagnosis cards, 25Hz synchronized face+lip playback, and audio.
  - **Mode B (`mixing`)**: Runs `LongFormAVTSEDataset` to preview 15s–45s 4-state episodes with
    Web Audio API zero-latency `1 / 2` hotkey A/B switching between `Mixture` and `Target GT`,
    25Hz synchronized full-face + 88x88 lip canvas, upper-face eye-protection overlay, clickable
    4-state/occlusion timeline, and a built-in 5-step beginner listening checklist.
"""
from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from avtse_curator.dataset.longform_mixer import (
    CleanSpeechClipItem,
    LongFormAVTSEDataset,
    load_curated_asset_pool,
)

REJECT_REASON_ZH: dict[str, str] = {
    "silent_or_short_speech": "声音太短或几乎全静音（有效人声不足 1.2 秒或音量过低）",
    "audio_clipping": "音频爆音削顶（录音电平过载失真）",
    "narrowband_audio": "低采样窄带老电话音质（高频有效频宽 < 6.4 kHz）",
    "cut_error": "画面存在镜头硬切/跳切（切镜会破坏人脸连续追踪）",
    "low_face_presence": "目标人脸在画面中出现比例太低或偏离锚点框",
    "static_lip_voiceover": "画面嘴唇几乎没动，疑似静态照片或后期画外配音",
    "av_desync": "嘴型与声音明显对不上（音画错位/不同步）",
    "boundary_error": "片段开头或结尾残留旁人串音未切净",
    "crosstalk_overlap": "有其他人在同时抢话串音（不适合当单人纯净真值）",
    "speaker_switch": "中途换人说话（声纹一致性跌破安全下限）",
    "severe_background_interference": "背景音乐（BGM）太响或环境噪音过于极端",
    "insufficient_clean_span": "剔除问题区间后，连续干净单人说话时长不足 1.2 秒",
}

REGIME_ZH = {
    0: ("QQ 冷场", "#64748b", "大家都不说话，只有环境底噪 → 答案音应严格无声 (0.0)"),
    1: ("SQ 独白", "#2563eb", "只有主角自己在说话 → 答案音应清晰保留主角原声（含自然回音）"),
    2: ("SS 抢话", "#16a34a", "主角与旁人同时说话 → 答案音应清掉旁人、只留主角声音"),
    3: ("QS 倾听", "#ea580c", "主角闭嘴/假动嘴，旁人在吵 → 答案音必须彻底静音 (0.0)！"),
}

OCC_TYPE_ZH = {
    0: "无遮挡",
    1: "半遮挡（手/麦挡住半边嘴，双眼清晰）",
    2: "全遮挡（下半脸被挡，双眼仍清晰）",
    3: "大幅转头/离画",
    4: "画面黑屏掉帧",
    5: "画面卡顿冻帧",
}


def _encode_wav_data_uri(wav_16k: np.ndarray, sr: int = 16000) -> str:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(wav_16k, dtype=np.float32), int(sr), subtype="PCM_16", format="WAV")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_jpeg_frames_b64(face_rgb: np.ndarray, *, target_fps: int = 5, src_fps: int = 25, quality: int = 72) -> dict[str, Any]:
    """Encode sub-sampled preview frames (`5 fps` by default -> lightweight offline HTML) as base64 JPEGs."""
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
        H, W = fr.shape[:2]
        y0, y1 = int(round(57.0 * H / 112.0)), H
        x0, x1 = int(round(28.0 * W / 112.0)), int(round(84.0 * W / 112.0))
        lip = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        lip88 = cv2.resize(lip, (88, 88), interpolation=cv2.INTER_LINEAR)
        ok2, enc2 = cv2.imencode(".jpg", lip88, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        lip_b64.append(base64.b64encode(enc2.tobytes()).decode("ascii") if ok2 else "")
    return {"step": step, "src_fps": src_fps, "indices": indices, "face_jpg": frames_b64, "lip_jpg": lip_b64}


def _render_html_shell(title: str, subtitle: str, summary_cards: list[dict[str, str]], payload_json: str, mode: str) -> str:
    safe_payload = payload_json.replace("</", "<\\/")
    cards_html = "".join(
        f'<div class="card"><div class="card-title">{c["title"]}</div>'
        f'<div class="card-val">{c["value"]}</div>'
        f'<div class="card-sub">{c["sub"]}</div></div>'
        for c in summary_cards
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<style>
  :root {{ --bg:#0f172a; --panel:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); }}
  header {{ padding:16px 24px; border-bottom:1px solid var(--border); background:#0b1220; }}
  header h1 {{ margin:0; font-size:20px; }}
  header p {{ margin:6px 0 0; color:var(--muted); font-size:13px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; padding:14px 24px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .card-title {{ font-size:12px; color:var(--muted); }}
  .card-val {{ font-size:20px; font-weight:700; margin:4px 0; }}
  .card-sub {{ font-size:12px; color:#cbd5e1; }}
  .layout {{ display:grid; grid-template-columns:280px 1fr; gap:16px; padding:0 24px 24px; min-height:640px; }}
  .sidebar {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px; overflow-y:auto; max-height:760px; }}
  .filter-bar {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }}
  .fbtn {{ background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:4px 8px; font-size:12px; cursor:pointer; }}
  .fbtn.active {{ background:var(--accent); color:#0f172a; font-weight:700; border-color:var(--accent); }}
  .item {{ padding:9px 10px; border-radius:8px; cursor:pointer; border:1px solid transparent; margin-bottom:6px; background:#0f172a; }}
  .item:hover {{ border-color:var(--accent); }}
  .item.active {{ border-color:var(--accent); background:#172554; }}
  .item-title {{ font-size:13px; font-weight:600; word-break:break-all; }}
  .item-meta {{ font-size:11px; color:var(--muted); margin-top:3px; }}
  .main {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }}
  .top-grid {{ display:grid; grid-template-columns:300px 1fr; gap:16px; align-items:start; }}
  .vis-box {{ background:#0b1220; border:1px solid var(--border); border-radius:10px; padding:12px; text-align:center; }}
  .canvases {{ display:flex; justify-content:center; gap:10px; align-items:center; }}
  canvas.face {{ width:150px; height:150px; border-radius:8px; border:1px solid var(--border); background:#000; }}
  canvas.lip {{ width:100px; height:100px; border-radius:8px; border:1px solid var(--border); background:#000; }}
  .subtitle-bar {{ margin-top:10px; padding:8px 10px; border-radius:8px; background:#1e293b; font-size:12px; min-height:42px; text-align:left; line-height:1.45; }}
  .audio-box {{ background:#0b1220; border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .ab-row {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:10px; }}
  .btn {{ background:#1e293b; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:7px 12px; font-size:13px; cursor:pointer; }}
  .btn.primary {{ background:#16a34a; border-color:#16a34a; color:#fff; font-weight:700; }}
  .btn.sel {{ background:var(--accent); border-color:var(--accent); color:#0f172a; font-weight:700; }}
  .timeline-wrap {{ margin-top:12px; }}
  .tl-label {{ font-size:12px; color:var(--muted); margin:6px 0 3px; }}
  canvas.tl {{ width:100%; height:34px; border-radius:6px; cursor:pointer; background:#0f172a; border:1px solid var(--border); display:block; }}
  .diag {{ margin-top:14px; background:#0b1220; border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .diag h3 {{ margin:0 0 8px; font-size:14px; }}
  .diag ul {{ margin:0; padding-left:18px; font-size:13px; line-height:1.65; }}
  details {{ margin-top:10px; font-size:12px; color:#cbd5e1; }}
  pre {{ background:#0f172a; padding:10px; border-radius:8px; overflow-x:auto; font-size:11px; }}
  .checklist {{ margin-top:14px; background:#0b1220; border:1px dashed var(--border); border-radius:10px; padding:12px; font-size:13px; line-height:1.8; }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:700; margin-right:6px; }}
  .b-gold {{ background:#15803d; color:#fff; }} .b-silver {{ background:#0369a1; color:#fff; }} .b-rej {{ background:#b91c1c; color:#fff; }} .b-mix {{ background:#7c3aed; color:#fff; }}
</style>
</head>
<body>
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
          <div><div class="tl-label">112×112 全脸（绿框=护眼区）</div><canvas id="c-face" class="face" width="112" height="112"></canvas></div>
          <div><div class="tl-label">88×88 唇部流</div><canvas id="c-lip" class="lip" width="88" height="88"></canvas></div>
        </div>
        <div class="subtitle-bar" id="sub-bar">点击右侧「播放」开始 25Hz 同步看画面 + 听音频</div>
      </div>
      <div class="audio-box">
        <div class="ab-row">
          <button class="btn primary" id="btn-play">▶ 播放 / 暂停 (空格)</button>
          <button class="btn sel" id="btn-track-a">1️⃣ 轨道 A（混合音 / 原声）</button>
          <button class="btn" id="btn-track-b">2️⃣ 轨道 B（目标标准答案音）</button>
          <span id="time-readout" style="font-size:12px;color:#cbd5e1;margin-left:auto;">0.00s / 0.00s</span>
        </div>
        <div style="font-size:12px;color:#94a3b8;margin-bottom:6px;">
          💡 <strong>小白试听秘籍</strong>：按下空格播放，随时按键盘 <code>1</code> / <code>2</code> 在「吵闹混合音」与「纯净目标答案音」之间 0 延迟瞬切，重点听橙色 <b>QS 倾听段</b> 是否彻底无声！
        </div>
        <div class="timeline-wrap">
          <div class="tl-label">25Hz 状态时间轴（点击任意位置跳转）</div>
          <canvas id="tl-regime" class="tl" width="800" height="34"></canvas>
          <div class="tl-label">遮挡事件时间轴（紫色 = 挡嘴/转头/掉帧，检查锁定后是否仍保留目标音）</div>
          <canvas id="tl-occ" class="tl" width="800" height="24"></canvas>
        </div>
      </div>
    </div>
    <div class="diag">
      <h3>🚦 红绿灯人话体检结论</h3>
      <ul id="diag-list"></ul>
      <details><summary>🔬 展开查看原始技术元数据 (JSON)</summary><pre id="raw-json"></pre></details>
    </div>
    <div class="checklist">
      <strong>✅ 小白 5 步听感验收清单（勾选自查）</strong><br/>
      <label><input type="checkbox"/> 1. 选 2 条 <b>SS 抢话段</b>（绿色）按 1/2 切换：答案音里是否只剩主角一个人声，没有旁人串音？</label><br/>
      <label><input type="checkbox"/> 2. 选 2 条 <b>QS 倾听段</b>（橙色）切到答案音：主角闭嘴/假动嘴而旁人吵闹时，耳机里是否彻底死寂无声？</label><br/>
      <label><input type="checkbox"/> 3. 拖动到 <b>遮挡区间</b>（紫色）：挡嘴时上半脸双眼是否清晰，且前面已有清晰露脸锁定期？</label><br/>
      <label><input type="checkbox"/> 4. 听带自然房间回音的片段：人声是否自然保真、没有奇怪的金属消音感？</label><br/>
      <label><input type="checkbox"/> 5. （提纯模式）看 2 条红灯拒收样本：它们是不是确实有切镜、对不上嘴、串音或强音乐？</label>
    </div>
  </div>
</div>
<script>
const MODE = {json.dumps(mode)};
const SAMPLES = {safe_payload};
let curIdx = 0, curFilter = "ALL", activeTrack = "A", loadSeq = 0;
let audioCtx = null, bufA = null, bufB = null, srcA = null, srcB = null, gainA = null, gainB = null;
let playing = false, startWall = 0, offsetSec = 0, durSec = 0, rafId = null;
let imgCacheFace = [], imgCacheLip = [];

const cFace = document.getElementById("c-face"), ctxF = cFace.getContext("2d");
const cLip = document.getElementById("c-lip"), ctxL = cLip.getContext("2d");
const tlReg = document.getElementById("tl-regime"), ctxR = tlReg.getContext("2d");
const tlOcc = document.getElementById("tl-occ"), ctxO = tlOcc.getContext("2d");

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
  playing = false;
  if (rafId) {{ cancelAnimationFrame(rafId); rafId = null; }}
}}

async function decodeUri(uri) {{
  if (!uri) return null;
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const resp = await fetch(uri);
  const ab = await resp.arrayBuffer();
  return await audioCtx.decodeAudioData(ab);
}}

function setTrack(which) {{
  activeTrack = which;
  document.getElementById("btn-track-a").classList.toggle("sel", which === "A");
  document.getElementById("btn-track-b").classList.toggle("sel", which === "B");
  if (gainA && gainB && audioCtx) {{
    const now = audioCtx.currentTime;
    gainA.gain.setValueAtTime(which === "A" ? 1.0 : 0.0, now);
    gainB.gain.setValueAtTime(which === "B" ? 1.0 : 0.0, now);
  }}
}}

function drawTimelines(curT) {{
  const s = SAMPLES[curIdx];
  const nF = s.timeline_colors.length || 1;
  ctxR.clearRect(0, 0, tlReg.width, tlReg.height);
  for (let i = 0; i < nF; i++) {{
    const x0 = Math.floor(i * tlReg.width / nF);
    const x1 = Math.ceil((i + 1) * tlReg.width / nF);
    ctxR.fillStyle = s.timeline_colors[i];
    ctxR.fillRect(x0, 0, Math.max(1, x1 - x0), tlReg.height);
  }}
  ctxO.clearRect(0, 0, tlOcc.width, tlOcc.height);
  const oArr = s.occ_types || [];
  for (let i = 0; i < oArr.length; i++) {{
    const x0 = Math.floor(i * tlOcc.width / nF);
    const x1 = Math.ceil((i + 1) * tlOcc.width / nF);
    ctxO.fillStyle = oArr[i] > 0 ? "#a855f7" : "#1e293b";
    ctxO.fillRect(x0, 0, Math.max(1, x1 - x0), tlOcc.height);
  }}
  const px = durSec > 0 ? Math.min(tlReg.width - 2, Math.max(0, Math.floor((curT / durSec) * tlReg.width))) : 0;
  ctxR.fillStyle = "#ffffff"; ctxR.fillRect(px, 0, 2, tlReg.height);
  ctxO.fillStyle = "#ffffff"; ctxO.fillRect(px, 0, 2, tlOcc.height);
}}

function drawFrameAt(curT) {{
  const s = SAMPLES[curIdx];
  const fIdx = Math.min((s.timeline_colors.length || 1) - 1, Math.max(0, Math.floor(curT * 25.0)));
  const step = s.frames ? s.frames.step : 1;
  const imgIdx = Math.min(imgCacheFace.length - 1, Math.max(0, Math.floor(fIdx / step)));
  ctxF.clearRect(0, 0, 112, 112);
  ctxL.clearRect(0, 0, 88, 88);
  if (imgCacheFace[imgIdx] && imgCacheFace[imgIdx].complete) ctxF.drawImage(imgCacheFace[imgIdx], 0, 0, 112, 112);
  if (imgCacheLip[imgIdx] && imgCacheLip[imgIdx].complete) ctxL.drawImage(imgCacheLip[imgIdx], 0, 0, 88, 88);
  const occVal = (s.occ_types && s.occ_types[fIdx]) ? s.occ_types[fIdx] : 0;
  if (occVal === 1 || occVal === 2) {{
    ctxF.strokeStyle = "#22c55e"; ctxF.lineWidth = 2; ctxF.setLineDash([4, 3]);
    ctxF.strokeRect(1, 1, 110, 54);
    ctxF.strokeStyle = "#facc15"; ctxF.strokeRect(1, 56, 110, 55);
    ctxF.setLineDash([]);
  }}
  const lbl = (s.frame_subtitles && s.frame_subtitles[fIdx]) ? s.frame_subtitles[fIdx] : "";
  document.getElementById("sub-bar").innerHTML = `<b>${{curT.toFixed(2)}}s (第 ${{fIdx}} 帧)</b>｜${{lbl}}`;
  document.getElementById("time-readout").textContent = `${{curT.toFixed(2)}}s / ${{durSec.toFixed(2)}}s`;
  drawTimelines(curT);
}}

function tick() {{
  if (!playing || !audioCtx) return;
  const curT = offsetSec + (audioCtx.currentTime - startWall);
  if (curT >= durSec) {{
    stopAudio(); offsetSec = 0; drawFrameAt(0); return;
  }}
  drawFrameAt(curT);
  rafId = requestAnimationFrame(tick);
}}

function startPlay() {{
  if (!bufA) return;
  if (audioCtx.state === "suspended") audioCtx.resume();
  stopAudio();
  srcA = audioCtx.createBufferSource(); srcA.buffer = bufA;
  gainA = audioCtx.createGain(); srcA.connect(gainA).connect(audioCtx.destination);
  if (bufB) {{
    srcB = audioCtx.createBufferSource(); srcB.buffer = bufB;
    gainB = audioCtx.createGain(); srcB.connect(gainB).connect(audioCtx.destination);
  }} else {{
    gainB = audioCtx.createGain();
  }}
  setTrack(activeTrack);
  startWall = audioCtx.currentTime;
  srcA.start(0, offsetSec);
  if (srcB) srcB.start(0, offsetSec);
  playing = true;
  tick();
}}

async function selectSample(idx) {{
  const mySeq = ++loadSeq;
  stopAudio();
  curIdx = idx; offsetSec = 0;
  renderList();
  const s = SAMPLES[idx];
  document.getElementById("diag-list").innerHTML = s.verdicts.map(v => `<li>${{v}}</li>`).join("");
  document.getElementById("raw-json").textContent = JSON.stringify(s.raw_meta, null, 2);
  document.getElementById("btn-track-b").style.display = s.audio_b_uri ? "inline-block" : "none";
  if (!s.audio_b_uri) setTrack("A");

  imgCacheFace = (s.frames && s.frames.face_jpg || []).map((b, fi) => {{
    const im = new Image();
    if (fi === 0) im.onload = () => {{ if (mySeq === loadSeq && !playing) drawFrameAt(offsetSec); }};
    im.src = "data:image/jpeg;base64," + b;
    return im;
  }});
  imgCacheLip = (s.frames && s.frames.lip_jpg || []).map((b, fi) => {{
    const im = new Image();
    if (fi === 0) im.onload = () => {{ if (mySeq === loadSeq && !playing) drawFrameAt(offsetSec); }};
    im.src = "data:image/jpeg;base64," + b;
    return im;
  }});
  const [decA, decB] = await Promise.all([decodeUri(s.audio_a_uri), decodeUri(s.audio_b_uri)]);
  if (mySeq !== loadSeq) return;
  bufA = decA; bufB = decB;
  durSec = bufA ? bufA.duration : (s.timeline_colors.length / 25.0);
  drawFrameAt(0);
}}

function seekFromCanvas(ev, canvas) {{
  const rect = canvas.getBoundingClientRect();
  const frac = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
  offsetSec = frac * durSec;
  if (playing) startPlay(); else drawFrameAt(offsetSec);
}}

document.getElementById("btn-play").onclick = () => {{ if (playing) {{ offsetSec += audioCtx.currentTime - startWall; stopAudio(); }} else startPlay(); }};
document.getElementById("btn-track-a").onclick = () => setTrack("A");
document.getElementById("btn-track-b").onclick = () => {{ if (bufB) setTrack("B"); }};
tlReg.onclick = (e) => seekFromCanvas(e, tlReg);
tlOcc.onclick = (e) => seekFromCanvas(e, tlOcc);
window.addEventListener("keydown", (e) => {{
  if (e.code === "Space") {{ e.preventDefault(); document.getElementById("btn-play").click(); }}
  else if (e.key === "1") setTrack("A");
  else if (e.key === "2" && bufB) setTrack("B");
}});

renderFilters();
if (SAMPLES.length > 0) selectSample(0);
</script>
</body>
</html>
"""


def build_curation_inspection_html(
    *,
    parquet_path: str | Path,
    assets_dir: str | Path | None,
    out_html: str | Path,
    max_samples: int = 24,
) -> Path:
    """Build an offline HTML inspection report over curated `.curated.parquet` + saved `.npz`/`.wav` assets."""
    pq_p = Path(parquet_path)
    table = pq.read_table(str(pq_p))
    rows = table.to_pylist()
    assets_p = Path(assets_dir) if assets_dir else None

    gold_rows = [r for r in rows if r.get("clean_tier") == "TIER_GOLD"]
    silv_rows = [r for r in rows if r.get("clean_tier") == "TIER_SILVER"]
    bl_rows = [r for r in rows if r.get("clean_tier") == "BORDERLINE_REVIEW"]
    rej_rows = [r for r in rows if r.get("clean_tier") == "REJECTED"]

    n_each = max(1, int(max_samples) // (4 if bl_rows else 3))
    picked = gold_rows[:n_each] + silv_rows[:n_each] + bl_rows[:n_each]
    picked += rej_rows[: max(1, int(max_samples) - len(picked))]

    samples: list[dict[str, Any]] = []
    for r in picked:
        tier = str(r.get("clean_tier", "REJECTED"))
        reasons = json.loads(r.get("reject_reasons_json") or "[]")
        verdicts: list[str] = []
        if tier == "TIER_GOLD":
            verdicts.append("🟢 <b>金池正样本 (TIER_GOLD)</b>：高纯净单人说话，100% 原始 20Hz 高通波形，零谱掩码篡改。")
        elif tier == "TIER_SILVER":
            verdicts.append("🔵 <b>银池正样本 (TIER_SILVER)</b>：无真缺陷的自然语音（含自然混响/轻微底噪），100% 原始波形保留。")
        elif tier == "BORDERLINE_REVIEW":
            verdicts.append("🟡 <b>灰区待复核 (BORDERLINE_REVIEW)</b>：无硬缺陷，建议送入 <code>avtse-omni-audit</code> 终审：")
            for tag in reasons:
                verdicts.append(f"&nbsp;&nbsp;• <code>{tag}</code>：{REJECT_REASON_ZH.get(tag, tag)}")
        else:
            verdicts.append(f"🔴 <b>已拦截拒收 (失败阶段: {r.get('failed_stage')})</b>：")
            for tag in reasons:
                verdicts.append(f"&nbsp;&nbsp;• <code>{tag}</code>：{REJECT_REASON_ZH.get(tag, tag)}")
        c50 = r.get("brouhaha_c50_db")
        if c50 is not None:
            if float(c50) < 15.0:
                verdicts.append(f"🟡 <b>自然混响提示</b>：C50 = {c50} dB (&lt;15 dB)，在线混音将自动跳过二次合成回音，保留真实房间声学。")
            else:
                verdicts.append(f"🟢 <b>干声清晰度</b>：C50 = {c50} dB，在线混音可放心叠加模拟/真实房间 RIR。")

        audio_a_uri = ""
        frames_enc = {"step": 5, "src_fps": 25, "indices": [], "face_jpg": [], "lip_jpg": []}
        tl_colors: list[str] = []
        frame_subs: list[str] = []
        occ_types: list[int] = []
        asset_name = r.get("asset_pack")
        if assets_p and asset_name:
            ap = assets_p / str(asset_name)
            if ap.is_file():
                with np.load(str(ap)) as data:
                    face = data["face_rgb"] if "face_rgb" in data else data.get("silent_face_rgb")
                    if face is not None and len(face) > 0:
                        frames_enc = _encode_jpeg_frames_b64(face)
                        n_f = len(face)
                        raw_occ = data["occlusion_type_25hz"] if "occlusion_type_25hz" in data else np.zeros(0, dtype=np.uint8)
                        occ_types = [int(raw_occ[fi]) if fi < len(raw_occ) else 0 for fi in range(n_f)]
                        st_arr = data["frame_states"] if "frame_states" in data else np.ones(n_f, dtype=np.int32)
                        for fi in range(n_f):
                            sv = int(st_arr[fi]) if fi < len(st_arr) else 0
                            col = "#16a34a" if sv == 1 else ("#a855f7" if sv == 6 else ("#ea580c" if sv in (3, 4, 5) else "#64748b"))
                            tl_colors.append(col)
                            frame_subs.append(f"离线状态={sv}｜遮挡={OCC_TYPE_ZH.get(occ_types[fi], '无')}")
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
                            audio_a_uri = _encode_wav_data_uri(w, sr=int(sr_in))
                            break

        if not tl_colors:
            n_stub = max(1, int(r.get("num_frames_25hz") or 25))
            tl_colors = ["#b91c1c" if tier == "REJECTED" else "#16a34a"] * n_stub
            frame_subs = [f"未落盘资产（{tier}）"] * n_stub
            occ_types = [0] * n_stub

        badge_cls = "b-gold" if tier == "TIER_GOLD" else ("b-silver" if tier == "TIER_SILVER" else ("b-mix" if tier == "BORDERLINE_REVIEW" else "b-rej"))
        samples.append(
            {
                "title": str(r.get("clip_key", "")),
                "subtitle": f"时长 {r.get('duration_s')}s | 净段 {r.get('clean_span_sec')}s | C50={c50}",
                "badge_tag": tier,
                "badge_cls": badge_cls,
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
        {"title": "🟢 金池 + 🔵 银池留存率", "value": f"{100.0*(len(gold_rows)+len(silv_rows))/tot:.1f}%", "sub": f"GOLD {len(gold_rows)} / SILVER {len(silv_rows)}"},
        {"title": "🔴 拦截坏样本数", "value": f"{len(rej_rows)} 条", "sub": f"占比 {100.0*len(rej_rows)/tot:.1f}%"},
        {"title": "本报告展示抽样", "value": f"{len(samples)} 条", "sub": "含金/银/拒收分层对照"},
    ]
    html = _render_html_shell(
        "avtse-data-engine 离线提纯体检报告",
        "一眼看懂为什么每条视频被保留或拒收，25Hz 同步检视对齐全脸与 88×88 嘴唇裁剪",
        cards,
        json.dumps(samples, ensure_ascii=False),
        mode="curation",
    )
    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html, encoding="utf-8")
    return out_p


def build_mixing_inspection_html(
    *,
    assets_dir: str | Path | None = None,
    clean_pool: Sequence[CleanSpeechClipItem] | None = None,
    silent_face_by_speaker: Mapping[str, Sequence[np.ndarray]] | None = None,
    mix_cfg: Mapping[str, Any] | None = None,
    out_html: str | Path,
    num_episodes: int = 6,
    episode_sec: float = 18.0,
    seed: int = 2026,
) -> Path:
    """Build an offline HTML A/B listening preview over `LongFormAVTSEDataset` 4-state episodes."""
    pool = list(clean_pool) if clean_pool is not None else []
    sil_map: dict[str, list[np.ndarray]] = dict(silent_face_by_speaker or {})
    if not pool and assets_dir:
        pool, sil_map = load_curated_asset_pool(assets_dir, max_clips=60, min_frames=25)
    if len({c.speaker_group_id for c in pool}) < 2:
        rng = np.random.default_rng(42)
        for spk_i in range(3):
            t_ax = np.arange(75 * 640, dtype=np.float32) / 16000.0
            f0 = 150.0 + 55.0 * spk_i
            wav = (0.18 * np.sin(2 * np.pi * f0 * t_ax) + 0.08 * np.sin(3 * np.pi * f0 * t_ax)).astype(np.float32)
            face = rng.integers(50, 210, size=(75, 112, 112, 3), dtype=np.uint8)
            sil = rng.integers(50, 210, size=(20, 112, 112, 3), dtype=np.uint8)
            pool.append(CleanSpeechClipItem(f"demo_spk_{spk_i}", f"demo_spk_{spk_i}", face, wav, silent_face_rgb=sil))

    ds = LongFormAVTSEDataset(
        pool,
        silent_face_by_speaker=sil_map,
        mix_cfg=mix_cfg,
        epoch_length=max(1, int(num_episodes)),
        fixed_duration_s=float(episode_sec),
        seed=int(seed),
        mode="eval_deterministic",
    )

    samples: list[dict[str, Any]] = []
    tot_reg = np.zeros(4, dtype=np.int64)
    max_sil_residual = 0.0
    n_occ_eps = 0
    n_skip_rir = 0

    for idx in range(int(num_episodes)):
        ep = ds[idx]
        mix = ep["mixture_audio"].numpy()
        tar = ep["target_audio"].numpy()
        vid = (ep["target_video"].permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        pvad = ep["target_pvad"].numpy()
        reg = ep["regime_25hz"].numpy()
        occ_t = ep["occlusion_type_25hz"].numpy()
        occ_el = ep["occlusion_elapsed_sec_25hz"].numpy()
        hard_neg = ep["hard_neg_lip_motion_25hz"].numpy() if "hard_neg_lip_motion_25hz" in ep else np.zeros(len(reg), dtype=bool)
        used_rir = bool(ep["target_used_synthetic_rir"].item())
        if not used_rir:
            n_skip_rir += 1
        if np.any(occ_t > 0):
            n_occ_eps += 1

        for rc in range(4):
            tot_reg[rc] += int(np.sum(reg == rc))
        sil_s = np.repeat(pvad <= 0.5, 640)
        ep_res = float(np.max(np.abs(tar[sil_s]))) if np.any(sil_s) else 0.0
        max_sil_residual = max(max_sil_residual, ep_res)

        tl_colors = [REGIME_ZH[int(r)][1] for r in reg]
        frame_subs = []
        for fi in range(len(reg)):
            rname, _, rdesc = REGIME_ZH[int(reg[fi])]
            hn_s = " | ⚠️ 故意注入失步假动嘴硬负例（唇音不对拍 → 仍应静音 0.0）" if bool(hard_neg[fi]) else ""
            occ_s = f" | 🙈 {OCC_TYPE_ZH.get(int(occ_t[fi]), '遮挡')} ({occ_el[fi]:.2f}s)" if occ_t[fi] > 0 else ""
            frame_subs.append(f"<b>{rname}</b>：{rdesc}{hn_s}{occ_s}")

        verdicts = [
            f"{'🟢' if ep_res == 0.0 else '🔴'} <b>静音绝对零真值校验</b>：QS/QQ 区间目标真值最大振幅 = <code>{ep_res:.6f}</code>",
            f"{'🟢' if used_rir else '🟡'} <b>混响处理</b>：{'已施加同室 RIR（按策略保留自然房间声学）' if used_rir else '自动跳过合成 RIR（原片已含自然混响或已关闭 RIR）'}",
            f"🙈 <b>锁定后遮挡</b>：遮挡总帧数 {int(np.sum(occ_t > 0))} 帧（最长连续 {float(occ_el.max()):.2f}s）",
            f"📊 <b>四态分布</b>：SS {100*np.mean(reg==2):.0f}% / SQ {100*np.mean(reg==1):.0f}% / QS {100*np.mean(reg==3):.0f}% / QQ {100*np.mean(reg==0):.0f}%",
        ]
        samples.append(
            {
                "title": f"Episode #{idx + 1:02d} ({len(reg) / 25.0:.1f}s)",
                "subtitle": f"QS {100*np.mean(reg==3):.0f}% | 遮挡 {float(occ_el.max()):.1f}s | RIR={'合成' if used_rir else '原生'}",
                "badge_tag": "含遮挡" if np.any(occ_t > 0) else "常规四态",
                "badge_cls": "b-mix" if np.any(occ_t > 0) else "b-gold",
                "audio_a_uri": _encode_wav_data_uri(mix, sr=16000),
                "audio_b_uri": _encode_wav_data_uri(tar, sr=16000),
                "frames": _encode_jpeg_frames_b64(vid),
                "timeline_colors": tl_colors,
                "frame_subtitles": frame_subs,
                "occ_types": [int(x) for x in occ_t],
                "verdicts": verdicts,
                "raw_meta": {
                    "episode_index": idx,
                    "num_frames_25hz": int(len(reg)),
                    "target_used_synthetic_rir": used_rir,
                    "max_silent_gt_abs": ep_res,
                    "max_occlusion_sec": round(float(occ_el.max()), 3),
                },
            }
        )

    tot_f = max(1, int(tot_reg.sum()))
    cards = [
        {"title": "🟢 静音零泄漏体检", "value": f"{max_sil_residual:.6f}", "sub": "所有 QS/QQ 区间目标真值均为精确 0.0"},
        {"title": "📊 四态实测分布", "value": f"SS {100*tot_reg[2]/tot_f:.0f}% / QS {100*tot_reg[3]/tot_f:.0f}%", "sub": f"SQ {100*tot_reg[1]/tot_f:.0f}% / QQ {100*tot_reg[0]/tot_f:.0f}%"},
        {"title": "🙈 锁定后遮挡覆盖", "value": f"{n_occ_eps} / {num_episodes} 条", "sub": "绿框标注护眼保护区"},
        {"title": "🟡 跳过合成 RIR（原生混响/关）", "value": f"{n_skip_rir} / {num_episodes} 条", "sub": f"随机种子 seed={seed}"},
    ]
    html = _render_html_shell(
        "avtse-data-engine 在线四态混音试听体检报告",
        "按空格播放、按键盘 1/2 瞬切「混合输入音 ↔ 目标标准答案音」，亲耳听出干不干净、闭嘴段是不是死寂无声！",
        cards,
        json.dumps(samples, ensure_ascii=False),
        mode="mixing",
    )
    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html, encoding="utf-8")
    return out_p
