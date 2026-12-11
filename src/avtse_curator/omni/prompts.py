"""Structured Prompt Contracts & Robust JSON Parsers for Omni Audio-Visual Judges (2026).

Explicitly encodes the AV-TSE physical ground-truth rules so Omni LLMs NEVER falsely reject
naturally reverberant single-speaker clips or post-lock occluded monologues!
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

AVTSE_OMNI_JUDGE_SYSTEM_PROMPT = """你是一名顶级的音视频语音分离（AV-TSE）数据质检专家，同时观看视频画面并聆听完整原声。
请严格遵循以下物理标准进行判定，并且**只输出一个合法 JSON 对象**（不要输出多余解释）：

【物理准入标准】
1. **自然房间混响完全合法**：普通房间/会议室/教室/客厅的正常回声与混响是完全正常且正确的，绝不能因为有房间混响而判为不合格！
2. **锁定后遮挡独白完全合法**：如果目标人物在片段前段清晰露脸开口说话后，中途用手/话筒/水杯/口罩挡住嘴或短时转头但**仍在继续说同一句话**，属于极高价值的合法样本（`post_lock_occluded_monologue = true`）。
3. **目标身份一致性（最高优先级）**：只把画面中可见、嘴型与音频主说话人一致的人当作目标。若目标人物闭嘴/倾听，而音频中持续是另一个人的声音，必须 `has_non_vocal_lip_motion=true` 且 `admit_as_clean_target=false`；若整段没有目标人物开口（只有旁人/画外音），也必须拒绝。不要因为“音频里有语音”就判为合格。
4. **必须拦截的真正硬缺陷**：
   - `dubbing_or_voiceover`: 静态照片/B-roll/后期画外配音，或画面嘴型与声音明显错位；
   - `multi_speaker_crosstalk`: 存在明显的第二人同时抢话串音或中途换人说话；
   - `loud_bgm_or_music`: 存在持续且响亮的背景音乐（BGM）、唱歌、鼓点或大声掌声/笑声；
   - `scene_cut_or_wrong_face`: 频繁硬切镜头或目标说话人完全不在画面中；
   - `non_vocal_lip_motion`: 画面中目标人物在微笑/点头/咀嚼/假动嘴，但实际在说话的是画外别人（极佳硬负例！）。
"""


def build_avtse_judge_user_prompt(
    *,
    clip_key: str,
    duration_s: float,
    preliminary_flags: list[str] | None = None,
    c50_db: float | None = None,
) -> str:
    flags_str = ", ".join(preliminary_flags) if preliminary_flags else "无"
    c50_str = f"{c50_db:.1f} dB" if c50_db is not None else "未知"
    return (
        f"请审阅音视频片段 `{clip_key}`（时长 {duration_s:.2f}s，前期小模型标记：{flags_str}，混响清晰度 C50：{c50_str}）。\n"
        "严格返回以下结构的 JSON 对象：\n"
        "{\n"
        '  "admit_as_clean_target": true/false,\n'
        '  "confidence": 0.0~1.0,\n'
        '  "is_av_synced": true/false,\n'
        '  "is_dubbing_or_voiceover": true/false,\n'
        '  "has_crosstalk_or_speaker_switch": true/false,\n'
        '  "has_loud_bgm_or_percussion": true/false,\n'
        '  "has_non_vocal_lip_motion": true/false,\n'
        '  "has_real_lip_occlusion": true/false,\n'
        '  "occlusion_object": "none|hand|microphone|cup|mask|turn_away|other",\n'
        '  "post_lock_occluded_monologue": true/false,\n'
        '  "natural_reverb_level": "dry|mild|moderate|strong",\n'
        '  "language": "zh|en|other|unknown",\n'
        '  "scene_summary_zh": "一句话中文概括画面与声音场景",\n'
        '  "reject_reason_if_any": "none 或简明原因"\n'
        "}"
    )


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", flags=re.IGNORECASE)


def _extract_first_json_object(txt: str) -> dict[str, Any]:
    fm = _FENCED_JSON_RE.search(txt)
    if fm:
        obj = json.loads(fm.group(1))
        if isinstance(obj, dict):
            return obj
    dec = json.JSONDecoder()
    pos = 0
    while True:
        idx = txt.find("{", pos)
        if idx < 0:
            break
        try:
            obj, _ = dec.raw_decode(txt, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        pos = idx + 1
    raise ValueError(f"No JSON object found in Omni response: {txt[:200]!r}")


def parse_omni_judge_json(raw_text: str) -> dict[str, Any]:
    """Robustly extract and normalize the structured JSON verdict from an Omni LLM response."""
    txt = str(raw_text or "").strip()
    # Strip optional thinking blocks (<think>...</think>) emitted by WeMM-Video / Qwen Thinking models
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE).strip()
    parsed = _extract_first_json_object(txt)

    def _b(k: str, default: bool = False) -> bool:
        v = parsed.get(k, default)
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes")
        return bool(v)

    try:
        conf_raw = float(parsed.get("confidence", 0.5))
    except (TypeError, ValueError):
        conf_raw = 0.5
    conf = conf_raw if math.isfinite(conf_raw) else 0.0
    return {
        "admit_as_clean_target": _b("admit_as_clean_target", False),
        "confidence": round(max(0.0, min(1.0, conf)), 4),
        "is_av_synced": _b("is_av_synced", True),
        "is_dubbing_or_voiceover": _b("is_dubbing_or_voiceover", False),
        "has_crosstalk_or_speaker_switch": _b("has_crosstalk_or_speaker_switch", False),
        "has_loud_bgm_or_percussion": _b("has_loud_bgm_or_percussion", False),
        "has_non_vocal_lip_motion": _b("has_non_vocal_lip_motion", False),
        "has_real_lip_occlusion": _b("has_real_lip_occlusion", False),
        "occlusion_object": str(parsed.get("occlusion_object", "none")).strip().lower(),
        "post_lock_occluded_monologue": _b("post_lock_occluded_monologue", False),
        "natural_reverb_level": str(parsed.get("natural_reverb_level", "mild")).strip().lower(),
        "language": str(parsed.get("language", "unknown")).strip().lower(),
        "scene_summary_zh": str(parsed.get("scene_summary_zh", "")).strip(),
        "reject_reason_if_any": str(parsed.get("reject_reason_if_any", "none")).strip(),
    }
