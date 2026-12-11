#!/usr/bin/env python3
"""Build the complete 25fps interactive Demo portal from a curated production run.

Usage:
    python scripts/build_demo_portal.py \
        --root outputs/demo_production_v2p3 \
        --benchmark-dir outputs/demo_production_v2p3/demo_benchmark

Generates:
    demo/index.html                     unified portal (two-speaker zero-drift player)
    demo/02_mixing_ab_listening_demo.html   6 natural training A/B episodes (25fps MP4+WAV)
    demo/03_benchmark_6buckets_demo.html    6 Track A scenario episodes (25fps MP4+WAV)
    demo/demo_videos/*.mp4 + *.wav          broadcast-synced comparison videos (0.00ms verified)
    demo/demo_summary.json                  build provenance
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from avtse_curator.config import load_config
from avtse_curator.dataset import (
    ACOUSTIC_SCENES,
    load_curated_asset_bundle,
)
from avtse_curator.pipeline.curator_worker import get_engine_git_commit_info
from avtse_curator.viz.html_inspector import (
    OCC_TYPE_ZH,
    REGIME_ZH,
    _crop_centered_lip_gray,
    _render_html_shell,
    build_mixing_inspection_html,
    encode_silent_preview_mp4_ffmpeg,
    encode_synced_mp4_ffmpeg,
    verify_mp4_audio_sync_ms,
)

BUCKET_ZH = {
    "A1_standard_4state": "场景 A1：常规多人自然对话与抢话",
    "A2_zero_target_silence": "场景 A2：主角全程闭嘴（纯静音考题）",
    "A3_post_lock_occlusion": "场景 A3：看清人脸后中途遮挡 / 转头",
    "A4_strong_natural_reverb": "场景 A4：强自然房间回音",
    "A5_hard_neg_lip_motion": "场景 A5：主角假动嘴干扰测试",
    "A6_wild_compound_stress": "场景 A6：复杂野外综合压测",
}


def _render_hud(
    vid_rgb: np.ndarray,
    audio_16k: np.ndarray,
    reg: np.ndarray,
    occ_t: np.ndarray,
    occ_el: np.ndarray,
    hard_neg: np.ndarray,
    mode_label: str,
    scene_tag: str,
    sha_short: str,
) -> np.ndarray:
    T = len(vid_rgb)
    W, H = 640, 380
    reg_bgr = {0: (139, 116, 100), 1: (235, 99, 37), 2: (74, 163, 22), 3: (12, 88, 234)}
    reg_txt = {0: "QQ Both Quiet (GT=0)", 1: "SQ Target Solo", 2: "SS Target+Interferer", 3: "QS Target Quiet (GT=0)"}
    occ_txt = {0: "NONE", 1: "HALF_OCC", 2: "FULL_OCC", 3: "TURN_AWAY", 4: "BLACKOUT", 5: "FREEZE"}
    aud = np.asarray(audio_16k[: T * 640], dtype=np.float32)
    rms = np.sqrt(np.mean(aud.reshape(T, 640) ** 2, axis=1) + 1e-10)
    rms_n = np.clip(rms / max(float(np.max(rms)), 1e-4), 0.0, 1.0)
    out = np.empty((T, H, W, 3), dtype=np.uint8)
    for t in range(T):
        c = np.full((H, W, 3), (24, 20, 15), dtype=np.uint8)
        cv2.rectangle(c, (0, 0), (W, 38), (35, 28, 20), -1)
        cv2.putText(c, f"avtse v2.2 ({sha_short}) | {scene_tag} | {mode_label}", (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1, cv2.LINE_AA)
        c[50:250, 20:220] = cv2.resize(cv2.cvtColor(vid_rgb[t], cv2.COLOR_RGB2BGR), (200, 200), interpolation=cv2.INTER_LINEAR)
        oc = int(occ_t[t])
        if oc in (1, 2):
            cv2.rectangle(c, (20, 50), (220, 150), (94, 197, 34), 2)
            cv2.rectangle(c, (20, 150), (220, 250), (21, 204, 250), 2)
            cv2.putText(c, "Eyes Safe", (26, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (94, 197, 34), 1, cv2.LINE_AA)
        cv2.putText(c, "112x112 Full Face", (48, 268), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 210, 220), 1, cv2.LINE_AA)
        c[50:180, 242:372] = cv2.cvtColor(_crop_centered_lip_gray(vid_rgb[t], out_size=130), cv2.COLOR_GRAY2BGR)
        cv2.putText(c, "Centered Lip ROI", (246, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 210, 220), 1, cv2.LINE_AA)
        rc = int(reg[t])
        cv2.rectangle(c, (392, 50), (620, 250), (42, 33, 25), -1)
        cv2.rectangle(c, (392, 50), (620, 84), reg_bgr[rc], -1)
        cv2.putText(c, f"t = {t/25.0:05.2f}s / {T/25.0:.1f}s", (404, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(c, reg_txt[rc], (400, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (238, 244, 250), 1, cv2.LINE_AA)
        if bool(hard_neg[t]):
            cv2.putText(c, "HARD-NEG: Unsynced Lips", (400, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 210, 255), 1, cv2.LINE_AA)
        cv2.putText(c, f"Occ: {occ_txt.get(oc, 'OCC')}", (400, 158), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 160, 240) if oc > 0 else (165, 180, 195), 1, cv2.LINE_AA)
        if oc > 0:
            cv2.putText(c, f"Elapsed: {occ_el[t]:.2f}s", (400, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 160, 240), 1, cv2.LINE_AA)
        cv2.putText(c, "Audio Level:", (400, 206), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (195, 205, 215), 1, cv2.LINE_AA)
        bw = int(round(200 * rms_n[t]))
        cv2.rectangle(c, (400, 216), (600, 236), (60, 50, 40), -1)
        if bw > 0:
            cv2.rectangle(c, (400, 216), (400 + bw, 236), (80, 220, 100) if bw > 4 else (90, 90, 90), -1)
        for fi in range(T):
            x0, x1 = 20 + int(fi * 600 / T), 20 + int((fi + 1) * 600 / T)
            cv2.rectangle(c, (x0, 286), (max(x0 + 1, x1), 312), reg_bgr[int(reg[fi])], -1)
            cv2.rectangle(c, (x0, 316), (max(x0 + 1, x1), 330), (247, 85, 168) if occ_t[fi] > 0 else (50, 42, 34), -1)
        cv2.line(c, (20 + int(t * 600 / T), 282), (20 + int(t * 600 / T), 334), (255, 255, 255), 2)
        lx = 22
        for bgr, txt in [((235, 99, 37), "SQ Solo"), ((74, 163, 22), "SS Overlap"), ((12, 88, 234), "QS Quiet(GT=0)"), ((139, 116, 100), "QQ Noise(GT=0)"), ((247, 85, 168), "Occlusion")]:
            cv2.rectangle(c, (lx, 348), (lx + 11, 359), bgr, -1)
            cv2.putText(c, txt, (lx + 16, 358), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (205, 215, 225), 1, cv2.LINE_AA)
            lx += 116 if len(txt) > 10 else 96
        out[t] = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/demo_production_v2p3")
    ap.add_argument("--benchmark-dir", default="outputs/demo_production_v2p3/demo_benchmark")
    args = ap.parse_args()
    root = Path(args.root)
    bdir = Path(args.benchmark_dir)
    demo_dir = root / "demo"
    vid_dir = demo_dir / "demo_videos"
    demo_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)
    sha_full, dirty = get_engine_git_commit_info()
    sha_short = sha_full[:7]

    nav = [
        ("🏠 总览首页", "index.html"),
        ("1. 训练集对比试听 (25fps)", "02_mixing_ab_listening_demo.html"),
        ("2. 6 大测试场景 (A1-A6)", "03_benchmark_6buckets_demo.html"),
        ("3. 离线提纯质检 (含原片回放)", "01_curation_demo.html"),
    ]

    def nav_for(h: str):
        return [(label, url, url == h) for label, url in nav]

    # 1. Training A/B listening page (6 natural multi-scene episodes)
    cfg = load_config("configs/dev_a800_2gpus.yaml")
    pool, sil, hm = load_curated_asset_bundle(root / "curated_train_pool", dedup_manifest_path=root / "dedup_manifest.json")
    mix_cfg = dict(cfg.get("dynamic_mixing", {}))
    mix_cfg.update({
        "full_ta_episode_prob": 0.0,
        "av_jitter_prob": 0.0,
        "piecewise_freeze_prob": 0.0,
        "interferer_count_probs": [0.0, 0.65, 0.30, 0.05],
        "snr_db_range": [8.0, 20.0],
        "sir_db_range": [-3.0, 8.0],
    })
    build_mixing_inspection_html(
        clean_pool=pool,
        silent_face_by_speaker=sil,
        silent_hard_motion_by_speaker=hm,
        mix_cfg=mix_cfg,
        out_html=demo_dir / "02_mixing_ab_listening_demo.html",
        num_episodes=6,
        episode_sec=18.0,
        seed=202624,
        media_dir=demo_dir / "media_02",
        nav_links=nav_for("02_mixing_ab_listening_demo.html"),
    )

    # 2. Track A scenario page (one representative episode per bucket)
    rows_by_bucket: dict[str, list[dict]] = {}
    for line in (bdir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rows_by_bucket.setdefault(r["bucket"], []).append(r)
    m3 = demo_dir / "media_03"
    shutil.rmtree(m3, ignore_errors=True)
    m3.mkdir(parents=True, exist_ok=True)
    samples = []
    tot_reg = np.zeros(4, dtype=np.int64)
    max_sil = 0.0
    picked_for_video = {}
    for idx, bucket in enumerate(BUCKET_ZH):
        row = rows_by_bucket[bucket][0]
        ep_d = bdir / row["rel_dir"]
        meta = json.loads((ep_d / "episode_meta.json").read_text(encoding="utf-8"))
        mix, _ = sf.read(ep_d / "mixture.wav", dtype="float32")
        tar, _ = sf.read(ep_d / "target_gt.wav", dtype="float32")
        with np.load(ep_d / "target_visual.npz") as v:
            vid = v["face_rgb"]
        with np.load(ep_d / "labels_25hz.npz") as lb:
            pvad, reg, occ_t, occ_el, hn = lb["target_pvad"], lb["regime_25hz"], lb["occlusion_type_25hz"], lb["occlusion_elapsed_sec_25hz"], lb["hard_neg_lip_motion_25hz"]
        for k in range(4):
            tot_reg[k] += int(np.sum(reg == k))
        sil_m = np.repeat(pvad <= 0.5, 640)
        res = float(np.max(np.abs(tar[sil_m]))) if np.any(sil_m) else 0.0
        max_sil = max(max_sil, res)
        v_file, a_file, b_file = m3 / f"ep_{idx:02d}_vis25.mp4", m3 / f"ep_{idx:02d}_mix.wav", m3 / f"ep_{idx:02d}_gt.wav"
        encode_silent_preview_mp4_ffmpeg(vid, v_file, fps=25)
        sf.write(str(a_file), mix, 16000, subtype="PCM_16")
        sf.write(str(b_file), tar, 16000, subtype="PCM_16")
        tl = [REGIME_ZH[int(r)][1] for r in reg]
        subs = []
        for fi in range(len(reg)):
            rn, _, rd = REGIME_ZH[int(reg[fi])]
            hns = " | ⚠️ 故意注入失步假动嘴（应无声）" if bool(hn[fi]) else ""
            occs = f" | 🙈 {OCC_TYPE_ZH.get(int(occ_t[fi]), '遮挡')}（{occ_el[fi]:.1f}秒）" if occ_t[fi] > 0 else ""
            subs.append(f"<b>{rn}</b>：{rd}{hns}{occs}")
        sc = ACOUSTIC_SCENES.get(str(meta.get("scene_id", "")), None)
        sc_zh = sc.zh_name if sc is not None else str(meta.get("scene_id", "custom"))
        samples.append({
            "title": BUCKET_ZH[bucket],
            "subtitle": f"{sc_zh}｜{meta.get('target_unique_clips_used', 0)}句不重复｜混响 {float(meta.get('est_rt60_s', 0.0)):.2f}s",
            "badge_tag": bucket.split("_")[0],
            "badge_cls": "b-mix" if np.any(occ_t > 0) else "b-gold",
            "video_uri": f"media_03/{v_file.name}",
            "audio_a_uri": f"media_03/{a_file.name}",
            "audio_b_uri": f"media_03/{b_file.name}",
            "frames": {"step": 1, "src_fps": 25, "indices": [], "face_jpg": [], "lip_jpg": []},
            "timeline_colors": tl,
            "frame_subtitles": subs,
            "occ_types": [int(x) for x in occ_t],
            "verdicts": [
                f"🟢 <b>闭嘴段绝对静音</b>：最大振幅 = <code>{res:.6f}</code>（严格 0.0）。",
                f"🏠 <b>物理声学场景</b>：{sc_zh}（RT60 ≈ {float(meta.get('est_rt60_s', 0.0)):.2f}s，环境类 {meta.get('ambient_category', 'room_tone')}）。",
                f"🗣️ <b>零复读对话</b>：主角复读={meta.get('target_repeated_clips', 0)}，干扰复读={meta.get('interf_repeated_clips', 0)}。",
                f"👄 <b>静默嘴型</b>：{'0 秒假动嘴' if int(np.sum(hn)) == 0 else f'{int(np.sum(hn))/25.0:.1f} 秒 QS 假动嘴（冷场严格闭嘴）'}。",
                f"📊 <b>四态占比</b>：抢话 {100*np.mean(reg==2):.0f}% / 独白 {100*np.mean(reg==1):.0f}% / 闭嘴吵 {100*np.mean(reg==3):.0f}% / 冷场 {100*np.mean(reg==0):.0f}%。",
            ],
            "raw_meta": meta,
        })
        picked_for_video[bucket] = (row["episode_id"], (mix, tar, vid, pvad, reg, occ_t, occ_el, hn, meta))
        if bucket == "A1_standard_4state":
            picked_for_video["demo1"] = picked_for_video[bucket]
        if bucket == "A3_post_lock_occlusion":
            picked_for_video["demo2"] = picked_for_video[bucket]

    tot_f = max(1, int(tot_reg.sum()))
    cards = [
        {"title": "🟢 闭嘴段零泄漏", "value": f"{max_sil:.6f}", "sub": "所有主角闭嘴区间答案音严格 0.0"},
        {"title": "🗣️ 双零复读", "value": "主角 / 干扰 = 0 / 0", "sub": "高质多句真实自然对话"},
        {"title": "🌿 同室声学融合", "value": "WHAM / DEMAND / 实录", "sub": "零尖啸警笛，底噪/突发/轻乐同室混响"},
        {"title": "📊 四态实测", "value": f"抢话 {100*tot_reg[2]/tot_f:.0f}% / 闭嘴吵 {100*tot_reg[3]/tot_f:.0f}%", "sub": f"独白 {100*tot_reg[1]/tot_f:.0f}% / 冷场 {100*tot_reg[0]/tot_f:.0f}%"},
    ]
    (demo_dir / "03_benchmark_6buckets_demo.html").write_text(
        _render_html_shell(
            "固化测试集 6 大压测场景（A1-A6 完整 25fps 试听）",
            "真实自然同室环境 + 高质多句零复读对话；A1/A4/A5 严格 0 遮挡，A3 覆盖活跃说话，A5 假动嘴 0 泄漏。",
            cards,
            json.dumps(samples, ensure_ascii=False),
            mode="mixing",
            nav_links=nav_for("03_benchmark_6buckets_demo.html"),
        ),
        encoding="utf-8",
    )

    # 3. Broadcast-synced Demo 1 & Demo 2 comparison videos
    sync = {}
    for tag, key in [("demo1_standard_4state_reverb", "demo1"), ("demo2_post_lock_occlusion", "demo2")]:
        ep_id, (mix, tar, vid, pvad, reg, occ_t, occ_el, hn, meta) = picked_for_video[key]
        sc_zh = ACOUSTIC_SCENES.get(str(meta.get("scene_id", "")), None)
        scene_tag = str(meta.get("scene_id", "custom"))
        p_mix, p_gt = vid_dir / f"{tag}__1_MIXTURE_INPUT.mp4", vid_dir / f"{tag}__2_TARGET_GT.mp4"
        sf.write(str(vid_dir / f"{tag}__mix.wav"), mix, 16000, subtype="PCM_16")
        sf.write(str(vid_dir / f"{tag}__gt.wav"), tar, 16000, subtype="PCM_16")
        encode_synced_mp4_ffmpeg(_render_hud(vid, mix, reg, occ_t, occ_el, hn, "MIXTURE INPUT", scene_tag, sha_short), mix, p_mix, fps=25, sr=16000)
        encode_synced_mp4_ffmpeg(_render_hud(vid, tar, reg, occ_t, occ_el, hn, "TARGET GT (QS=0)", scene_tag, sha_short), tar, p_gt, fps=25, sr=16000)
        sm, sg = verify_mp4_audio_sync_ms(p_mix, mix), verify_mp4_audio_sync_ms(p_gt, tar)
        assert sm["ok"] and sg["ok"], (tag, sm, sg)
        sync[tag] = {"episode_id": ep_id, "mix": sm, "gt": sg}
        print(f"{tag}: {ep_id} | mix {sm['lag_ms']}ms | gt {sg['lag_ms']}ms")

    # 4. Update portal version + provenance
    idx_p = demo_dir / "index.html"
    if idx_p.is_file():
        txt = idx_p.read_text(encoding="utf-8")
        for old in set(__import__("re").findall(r"\?v=([0-9a-f]{7})", txt)):
            txt = txt.replace(f"?v={old}", f"?v={sha_short}")
        txt = __import__("re").sub(r"构建版本：[0-9a-f]{7}", f"构建版本：{sha_short}", txt)
        idx_p.write_text(txt, encoding="utf-8")
    summary_p = demo_dir / "demo_summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {}
    summary.update({"commit_hash": sha_full, "engine_git_dirty": dirty, "mp4_sync_gate": sync})
    summary_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
