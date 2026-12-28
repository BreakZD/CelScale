from __future__ import annotations

import os
import subprocess
import sys
import time
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from celscale_mosaic import mosaic_filter
from celscale_adaptive import analyze, realtime_probe, VS_RIFE_VERSION
from celscale_hw_advisor import (
    CREATE_NO_WINDOW,
    SystemProfile,
    choose_optimal_player_plan,
    is_legacy_amd_bfrc_gpu,
    bfrc_supports_rates,
)


@dataclass
class EffectivePlayerPlan:
    mode_id: str  # both | upscale_only | interp_only | lightweight
    content_type: str  # anime | live
    mode_label_en: str
    mode_label_ko: str
    gpu_index: int
    gpu_name: str
    vo: str
    gpu_api: str
    hwdec: str
    shader_tier: str  # hq | balanced | fast | off
    live_hq_scaler: bool  # True -> ewa_lanczossharp + sigmoid + deband
    interpolation: bool
    tscale: str
    reason_en: str
    reason_ko: str


def resolve_effective_player_plan(
    hw: SystemProfile,
    content_type: str = "anime",
    gpu_override: int = -1,
    player_mode: str = "auto",  # auto | both | upscale_only | interp_only | lightweight
    src_w: int = 1280,
    src_h: int = 720,
    src_fps: float = 0.0,
    display_hz: float = 60.0,
) -> EffectivePlayerPlan:
    base = choose_optimal_player_plan(hw, content_type=content_type, gpu_override=gpu_override)
    gpu = hw.get_gpu(base.gpu_index)
    score = gpu.priority_score if gpu else 0
    is_4k_src = max(src_w, src_h) >= 2000
    is_live = content_type == "live"

    live_hq = False
    shader_tier = "off"
    interp = False

    if is_live:
        if player_mode == "both":
            mode_id, live_hq, interp = "both", True, True
            r_en = f"Manual Live-Action Both: EWA LanczosSharp + Deband + Smooth Interp ({base.gpu_name})"
            r_ko = f"수동 실사 동시 적용: EWA LanczosSharp + 디밴딩 + 프레임 보간 ({base.gpu_name})"
        elif player_mode == "upscale_only":
            mode_id, live_hq, interp = "upscale_only", True, False
            r_en = f"Manual Live-Action Upscale: EWA LanczosSharp + Deband ({base.gpu_name})"
            r_ko = f"수동 실사 확대 전용: EWA LanczosSharp + 디밴딩 (보간 끔)"
        elif player_mode == "interp_only":
            mode_id, live_hq, interp = "interp_only", False, True
            r_en = "Manual Live-Action Interp: Smooth display-resample (standard scaler)"
            r_ko = "수동 실사 보간 전용: 부드러운 프레임 보간 (기본 스케일러)"
        elif player_mode == "lightweight":
            mode_id, live_hq, interp = "lightweight", False, False
            r_en = f"Manual Lightweight: Direct HW decode ({base.gpu_name})"
            r_ko = f"수동 경량 재생: 하드웨어 디코딩 전용 ({base.gpu_name})"
        else:
            if score >= 65:
                if is_4k_src:
                    mode_id, live_hq, interp = "interp_only", False, True
                    r_en = f"4K Live-Action on {base.gpu_name} — smooth interpolation (no upscale needed)"
                    r_ko = f"4K 실사 영화 ({base.gpu_name}) — 업스케일 불필요, 부드러운 프레임 보간 집중"
                else:
                    mode_id, live_hq, interp = "both", True, True
                    r_en = f"Live-Action on {base.gpu_name} — EWA LanczosSharp + Deband + Smooth Interp"
                    r_ko = f"실사 영화 ({base.gpu_name}) — EWA LanczosSharp 고화질 확대 + 디밴딩 + 보간 동시 실행"
            elif score >= 44:
                mode_id, live_hq, interp = "interp_only", False, True
                r_en = f"Mid/Legacy GPU ({base.gpu_name}) — Live-Action smooth interpolation"
                r_ko = f"중급/구형 GPU ({base.gpu_name}) — 드롭 방지를 위해 실사 프레임 보간 우선"
            else:
                mode_id, live_hq, interp = "lightweight", False, False
                r_en = f"Low-power GPU/CPU ({base.gpu_name}) — Direct lightweight movie playback"
                r_ko = f"저전력 GPU/CPU ({base.gpu_name}) — 끊김 방지 경량 직접 재생"
    else:
        if player_mode == "both":
            mode_id = "both"
            shader_tier = "hq" if (score >= 90 and not is_4k_src) else ("balanced" if score >= 50 else "fast")
            interp = True
            r_en = f"Manual Anime Both: Anime4K {shader_tier.upper()} + Smooth Interp ({base.gpu_name})"
            r_ko = f"수동 애니 동시 적용: Anime4K {shader_tier.upper()} + 실시간 프레임 보간 ({base.gpu_name})"
        elif player_mode == "upscale_only":
            mode_id = "upscale_only"
            shader_tier = "hq" if score >= 85 else ("balanced" if score >= 44 else "fast")
            interp = False
            r_en = f"Manual Anime Upscale: Anime4K {shader_tier.upper()} (interpolation off)"
            r_ko = f"수동 애니 확대 전용: Anime4K {shader_tier.upper()} (프레임 보간 끔)"
        elif player_mode == "interp_only":
            mode_id, shader_tier, interp = "interp_only", "off", True
            r_en = "Manual Anime Interp: Smooth display-resample (Anime4K off)"
            r_ko = "수동 애니 보간 전용: 부드러운 프레임 보간 (Anime4K 끔)"
        elif player_mode == "lightweight":
            mode_id, shader_tier, interp = "lightweight", "off", False
            r_en = f"Manual Lightweight: Direct HW decode ({base.gpu_name})"
            r_ko = f"수동 경량 재생: 하드웨어 디코딩 전용 ({base.gpu_name})"
        else:
            if score >= 90:
                if is_4k_src:
                    mode_id, shader_tier, interp = "both", "fast", True
                    r_en = f"4K Anime on {base.gpu_name} — Anime4K Fast + Smooth Interp"
                    r_ko = f"4K 애니 ({base.gpu_name}) — Anime4K Fast + 부드러운 프레임 보간"
                else:
                    mode_id, shader_tier, interp = "both", "hq", True
                    r_en = f"High-tier GPU ({base.gpu_name}) — Anime4K HQ + Smooth Interp"
                    r_ko = f"고성능 GPU ({base.gpu_name}) — Anime4K HQ 확대 + 프레임 보간 동시 실행"
            elif score >= 65:
                if is_4k_src:
                    mode_id, shader_tier, interp = "interp_only", "off", True
                    r_en = f"Mid-tier GPU ({base.gpu_name}) + 4K Anime — Interp only to prevent drops"
                    r_ko = f"중급 GPU ({base.gpu_name}) + 4K 애니 — 드롭 방지를 위해 보간만 적용"
                else:
                    mode_id, shader_tier, interp = "both", "balanced", True
                    r_en = f"Mid-tier GPU ({base.gpu_name}) — Anime4K Balanced + Smooth Interp"
                    r_ko = f"중급 GPU ({base.gpu_name}) — Anime4K 균형 확대 + 프레임 보간 동시 실행"
            elif score >= 44:
                mode_id, shader_tier, interp = "upscale_only", "fast", False
                r_en = f"Legacy/APU GPU ({base.gpu_name}) — Anime4K Fast upscale only"
                r_ko = f"구형/내장 GPU ({base.gpu_name}) — 드롭 방지 Anime4K Fast 확대 전용"
            else:
                mode_id, shader_tier, interp = "lightweight", "off", False
                r_en = f"Low-power GPU/CPU ({base.gpu_name}) — Direct lightweight playback"
                r_ko = f"저전력 GPU/CPU ({base.gpu_name}) — 끊김 방지 경량 직접 재생"

    if player_mode == "auto":
        # Do not spend GPU time synthesizing frames above display cadence.
        limited = src_fps >= max(1, display_hz) * 0.98
        if limited:
            interp = False
        if shader_tier != "off":
            if src_fps > 50 and (is_4k_src or score < 90):
                shader_tier = "off" if is_4k_src else "fast"
            shader_tier = anime4k_effective_tier(hw.engines.anime4k_dir, shader_tier)
        upscale = live_hq or shader_tier != "off"
        mode_id = ("both" if interp else "upscale_only") if upscale else ("interp_only" if interp else "lightweight")
        if limited or (not is_live and not upscale):
            r_en = f"{src_w}×{src_h} · {src_fps:.2f} fps · {display_hz:.0f} Hz · {base.gpu_name}"
            r_ko = r_en

    lbl_map = {
        "both": ("Movie HQ + Interp", "실사 고화질 + 보간") if is_live else ("Anime4K + Interp", "애니 확대 + 보간"),
        "upscale_only": ("Movie HQ Scaler", "실사 고화질 확대") if is_live else ("Anime4K Only", "애니 확대 전용"),
        "interp_only": ("Interpolation Only", "프레임 보간 전용"),
        "lightweight": ("Lightweight Direct", "경량 직접 재생"),
    }
    en_lbl, ko_lbl = lbl_map[mode_id]

    return EffectivePlayerPlan(
        mode_id=mode_id,
        content_type=content_type,
        mode_label_en=en_lbl,
        mode_label_ko=ko_lbl,
        gpu_index=base.gpu_index,
        gpu_name=base.gpu_name,
        vo=base.vo,
        gpu_api=base.gpu_api,
        hwdec=base.hwdec,
        shader_tier=shader_tier,
        live_hq_scaler=live_hq,
        interpolation=interp,
        tscale=base.tscale,
        reason_en=r_en,
        reason_ko=r_ko,
    )


def _pick_anime4k_shaders(shader_dir: Optional[Path], tier: str) -> list[Path]:
    if not shader_dir or not shader_dir.is_dir() or tier == "off":
        return []
    all_glsl = list(shader_dir.rglob("*.glsl"))
    if not all_glsl:
        return []

    def find_one(substr: str) -> Optional[Path]:
        low_s = substr.lower()
        cands = [p for p in all_glsl if low_s in p.stem.lower()]
        if not cands:
            return None
        # Prefer the exact shader (stem ends with the name) over a longer
        # variant that merely contains it (e.g. Restore_CNN_Soft_M).
        cands.sort(key=lambda p: (0 if p.stem.lower().endswith(low_s) else 1, len(p.name)))
        return cands[0]

    if tier == "hq":
        names = ["Clamp_Highlights", "Restore_CNN_VL", "Upscale_CNN_x2_VL", "AutoDownscalePre_x2", "Upscale_CNN_x2_M"]
    elif tier == "balanced":
        names = ["Clamp_Highlights", "Restore_CNN_M", "Upscale_CNN_x2_M"]
    else:
        names = ["Clamp_Highlights", "Upscale_CNN_x2_S"]

    picked: list[Path] = []
    for nm in names:
        p = find_one(nm)
        if p is None:
            # Partial set: running 2 of 5 HQ shaders is not "Anime4K HQ".
            # Report nothing so the caller downgrades the tier honestly.
            return []
        if p not in picked:
            picked.append(p)
    return picked


_TIER_ORDER = ("hq", "balanced", "fast")


def anime4k_effective_tier(shader_dir: Optional[Path], tier: str) -> str:
    """Highest tier at or below `tier` whose full shader set exists."""
    if tier not in _TIER_ORDER:
        return "off"
    for cand in _TIER_ORDER[_TIER_ORDER.index(tier):]:
        if _pick_anime4k_shaders(shader_dir, cand):
            return cand
    return "off"


def _ensure_mpv_input_conf(app_dir: Path) -> Path:
    conf_path = app_dir / "celscale_input.conf"
    conf_text = (
        "# CelScale Real-Time Player Keybindings (PotPlayer Style)\n"
        "ENTER cycle fullscreen\n"
        "Alt+ENTER cycle fullscreen\n"
        "f cycle fullscreen\n"
        "MBTN_LEFT_DBL cycle fullscreen\n"
        "ESC set fullscreen no\n"
        "SPACE cycle pause\n"
        "UP osd-msg-bar add volume 5\n"
        "DOWN osd-msg-bar add volume -5\n"
        "WHEEL_UP osd-msg-bar add volume 5\n"
        "WHEEL_DOWN osd-msg-bar add volume -5\n"
        "m osd-msg cycle mute\n"
        "RIGHT osd-msg-bar seek 5\n"
        "LEFT osd-msg-bar seek -5\n"
        "Shift+RIGHT osd-msg-bar seek 30\n"
        "Shift+LEFT osd-msg-bar seek -30\n"
        "Ctrl+RIGHT osd-msg-bar seek 60\n"
        "Ctrl+LEFT osd-msg-bar seek -60\n"
        "< osd-msg add sub-delay -0.5\n"
        ", osd-msg add sub-delay -0.5\n"
        "> osd-msg add sub-delay 0.5\n"
        ". osd-msg add sub-delay 0.5\n"
        "/ osd-msg set sub-delay 0\n"
        "a osd-msg cycle audio\n"
        "Alt+a osd-msg cycle audio\n"
        "# osd-msg cycle audio\n"
        "s osd-msg cycle sub\n"
        "Alt+l osd-msg cycle sub\n"
        "v osd-msg cycle sub-visibility\n"
        "Alt+h osd-msg cycle sub-visibility\n"
        "c osd-msg add speed 0.1\n"
        "x osd-msg add speed -0.1\n"
        "z osd-msg set speed 1.0\n"
        "[ osd-msg ab-loop\n"
        "] osd-msg ab-loop\n"
        "\\ osd-msg set ab-loop-a no; set ab-loop-b no; show-text \"A-B Loop Cleared\"\n"
        "Ctrl+e osd-msg screenshot video\n"
        "TAB script-binding stats/display-stats-toggle\n"
    )
    try:
        conf_path.write_text(conf_text, encoding="utf-8")
    except OSError:
        conf_path = Path(tempfile.gettempdir()) / "celscale_input.conf"
        conf_path.write_text(conf_text, encoding="utf-8")
    return conf_path


def _ensure_mpv_potplayer_lua(
    app_dir: Path,
    shader_dir: Optional[Path],
    plan: EffectivePlayerPlan,
    initial_look_desc: str,
) -> Path:
    sep = ";" if os.name == "nt" else ":"

    def _lua_str(paths: list[Path]) -> str:
        joined = sep.join(str(p.resolve()) for p in paths)
        return joined.replace("\\", "\\\\").replace('"', '\\"')

    def _esc(val: str) -> str:
        return val.replace("\\", "\\\\").replace('"', '\\"')

    sh_fast = _lua_str(_pick_anime4k_shaders(shader_dir, "fast"))
    sh_bal = _lua_str(_pick_anime4k_shaders(shader_dir, "balanced"))
    sh_hq = _lua_str(_pick_anime4k_shaders(shader_dir, "hq"))
    name_fast = "Anime4K Fast" if sh_fast else "Anime4K Fast (shaders not installed)"
    name_bal = "Anime4K Balanced" if sh_bal else "Anime4K Balanced (shaders not installed)"
    name_hq = "Anime4K HQ" if sh_hq else "Anime4K HQ (shaders not installed)"
    if plan.content_type == "live" and plan.live_hq_scaler:
        init_idx = 2
    elif plan.content_type == "live":
        init_idx = 1
    else:
        init_idx = {"off": 1, "fast": 3, "balanced": 4, "hq": 5}.get(plan.shader_tier, 1)

    lua_template = r'''
local function rife_enabled()
    for _, f in ipairs(mp.get_property_native("vf") or {}) do
        if f.label == "cs_rife" and f.enabled ~= false then return true end
    end
    return false
end
local last_drops, overload = 0, 0
mp.add_periodic_timer(2, function()
    local drops = mp.get_property_number("frame-drop-count", 0) + mp.get_property_number("decoder-frame-drop-count", 0)
    if rife_enabled() and not mp.get_property_bool("pause") then
        overload = drops - last_drops >= 4 and overload + 1 or 0
        if overload >= 2 then
            mp.commandv("vf", "remove", "@cs_rife")
            mp.set_property("video-sync", "display-resample")
            mp.set_property_bool("interpolation", true)
            mp.osd_message("RIFE overload - Smooth playback", 3)
            overload = 0
        end
    end
    last_drops = drops
end)
-- CelScale v1.3.2 PotPlayer-Style Real-Time Controller + Live Pipeline HUD (Lua for mpv)

local active_gpu = "__GPU_NAME__"
local active_look = "__INIT_LOOK__"
local content_tag = "__CONTENT_TAG__"

local upscale_presets = {
    { name = "Off (Standard Lanczos)",  shaders = "",           scale = "lanczos",          deband = "no"  },
    { name = "Live-Action HQ (EWA+DB)", shaders = "",           scale = "ewa_lanczossharp", deband = "yes" },
    { name = "__NAME_FAST__", shaders = "__SH_FAST__", scale = "spline36",        deband = "no"  },
    { name = "__NAME_BAL__",  shaders = "__SH_BAL__",  scale = "spline36",        deband = "no"  },
    { name = "__NAME_HQ__",   shaders = "__SH_HQ__",   scale = "spline36",        deband = "no"  },
}
local up_idx = __INIT_IDX__

local hud_pinned = false
local hud_timer = nil

local function build_live_hud_text()
    local src_w = mp.get_property_number("video-params/w", 0)
    local src_h = mp.get_property_number("video-params/h", 0)
    local out_w = mp.get_property_number("osd-width", 0)
    local out_h = mp.get_property_number("osd-height", 0)
    local src_fps = mp.get_property_number("container-fps", 0)
    if src_fps <= 0 then
        src_fps = mp.get_property_number("estimated-vf-fps", 0)
    end
    local disp_fps = mp.get_property_number("display-fps", 0)
    local interp_cfg = mp.get_property_bool("interpolation", false)
    local interp_act = mp.get_property_bool("interpolation-active", false)

    local shaders = mp.get_property_native("glsl-shaders") or {}
    local sh_count = #shaders
    local cur_scale = mp.get_property("scale", "lanczos")
    local up_status = upscale_presets[up_idx].name
    if sh_count > 0 then
        up_status = string.format("ACTIVE (%s · %d shaders)", upscale_presets[up_idx].name, sh_count)
    elseif cur_scale == "ewa_lanczossharp" then
        up_status = "ACTIVE (Live-Action EWA LanczosSharp + Deband)"
    end

    local interp_status = "OFF"
    local eff_fps_str = string.format("%.2f fps", src_fps)
    if rife_enabled() then
        interp_status = "RIFE v__RIFE__"
        eff_fps_str = string.format("%.2f -> %.2f fps", src_fps, 2*src_fps)
    elseif interp_act then
        interp_status = "ACTIVE (Smooth)"
        eff_fps_str = string.format("%.2f -> %.1f Hz", src_fps, disp_fps)
    elseif interp_cfg then
        interp_status = "ON (Standby)"
        eff_fps_str = string.format("%.2f -> %.1f Hz", src_fps, disp_fps)
    end

    local drops = mp.get_property_number("frame-drop-count", 0)
    local delayed = mp.get_property_number("vo-delayed-frame-count", 0)
    local hwdec_cur = mp.get_property("hwdec-current", "no")

    return string.format(
        "CelScale Live HUD [%s | I: Toggle]%s\n" ..
        "Resolution : %dx%d -> %dx%d  |  Upscale: %s\n" ..
        "Frame Rate : %s  |  Interp: %s\n" ..
        "Performance: Drops %d  |  Delayed %d  |  HWDec: %s  |  GPU: %s\n" ..
        "Look Filter: %s\n" ..
        "[F5] Aspect  [F6] Look  [F7] Upscale Mode  [F8] Interp  [Alt+O] Sub  [I] Live HUD",
        content_tag,
        hud_pinned and " (PINNED)" or "",
        src_w, src_h, out_w, out_h, up_status,
        eff_fps_str, interp_status,
        drops, delayed, hwdec_cur, active_gpu,
        active_look
    )
end

local function show_hud_once(dur)
    mp.osd_message(build_live_hud_text(), dur or 4.5)
end

local function toggle_live_hud()
    hud_pinned = not hud_pinned
    if hud_pinned then
        show_hud_once(2.0)
        if not hud_timer then
            hud_timer = mp.add_periodic_timer(0.5, function()
                if hud_pinned then
                    mp.osd_message(build_live_hud_text(), 1.2)
                end
            end)
        else
            hud_timer:resume()
        end
    else
        if hud_timer then
            hud_timer:stop()
        end
        mp.osd_message("CelScale Live HUD: OFF", 1.2)
    end
end

mp.register_event("file-loaded", function()
    local tracks = mp.get_property_native("track-list") or {}
    local ext_id = nil
    for _, t in ipairs(tracks) do
        if t.type == "sub" and t.external then
            ext_id = t.id
            break
        end
    end
    if ext_id then
        mp.set_property_number("sid", ext_id)
    end
    mp.add_timeout(0.5, function() show_hud_once(5.0) end)
end)

mp.add_key_binding("i", "celscale-toggle-hud", toggle_live_hud)

local aspect_presets = {
    { name = "Original",      ar = "-1",    ps = 0.0 },
    { name = "16:9",          ar = "16:9",  ps = 0.0 },
    { name = "4:3",           ar = "4:3",   ps = 0.0 },
    { name = "21:9 (Cinema)", ar = "21:9",  ps = 0.0 },
    { name = "16:10",         ar = "16:10", ps = 0.0 },
    { name = "Fill Screen",   ar = "-1",    ps = 1.0 },
}
local ar_idx = 1
local function cycle_aspect()
    ar_idx = (ar_idx % #aspect_presets) + 1
    local p = aspect_presets[ar_idx]
    mp.set_property("video-aspect-override", p.ar)
    mp.set_property_number("panscan", p.ps)
    mp.osd_message("Aspect Ratio: " .. p.name, 2.2)
end
mp.add_key_binding("F5", "celscale-aspect-f5", cycle_aspect)
mp.add_key_binding("Shift+a", "celscale-aspect-a", cycle_aspect)

local look_presets = {
    { name = "Neutral (Off)",  b = 0, c = 0, s = 0,  g = 0,  sh = 0.00 },
    { name = "Anime Crisp",    b = 0, c = 4, s = 8,  g = 0,  sh = 0.28 },
    { name = "Vivid Pop",      b = 1, c = 8, s = 18, g = -4, sh = 0.35 },
    { name = "Cinema Rich",    b = 0, c = 6, s = 6,  g = 3,  sh = 0.18 },
    { name = "Clean & Sharp",  b = 0, c = 3, s = 4,  g = 0,  sh = 0.22 },
}
local look_idx = 1
mp.add_key_binding("F6", "celscale-cycle-look", function()
    look_idx = (look_idx % #look_presets) + 1
    local p = look_presets[look_idx]
    active_look = p.name
    mp.set_property_number("brightness", p.b)
    mp.set_property_number("contrast", p.c)
    mp.set_property_number("saturation", p.s)
    mp.set_property_number("gamma", p.g)
    mp.set_property_number("sharpen", p.sh)
    mp.osd_message("Look Filter: " .. p.name, 2.2)
end)

mp.add_key_binding("F7", "celscale-cycle-shader", function()
    up_idx = (up_idx % #upscale_presets) + 1
    local p = upscale_presets[up_idx]
    mp.commandv("change-list", "glsl-shaders", "set", p.shaders)
    mp.set_property("scale", p.scale)
    mp.set_property("cscale", p.scale)
    mp.set_property("deband", p.deband)
    mp.osd_message("Upscale Mode: " .. p.name, 2.5)
end)

mp.add_key_binding("F8", "celscale-toggle-interp", function()
    if rife_enabled() then
        mp.commandv("vf", "remove", "@cs_rife")
        mp.osd_message("RIFE: OFF", 2)
        return
    end
    local cur = mp.get_property_bool("interpolation", false)
    if cur then
        mp.set_property_bool("interpolation", false)
        mp.set_property("video-sync", "audio")
        mp.osd_message("Frame Interpolation: OFF", 2.2)
    else
        mp.set_property("video-sync", "display-resample")
        mp.set_property_bool("interpolation", true)
        mp.osd_message("Frame Interpolation: ON (Smooth)", 2.2)
    end
end)

mp.add_key_binding("Alt+o", "celscale-load-ext-sub", function()
    local ps = "Add-Type -AssemblyName System.Windows.Forms; " ..
        "$f = New-Object System.Windows.Forms.OpenFileDialog; " ..
        "$f.Title = 'Select External Subtitle (ASS, SMI, SRT, SUB, VTT)'; " ..
        "$f.Filter = 'Subtitle Files|*.ass;*.ssa;*.smi;*.srt;*.sub;*.vtt|All Files|*.*'; " ..
        "if ($f.ShowDialog() -eq 'OK') { [Console]::Out.Write($f.FileName) }"
    local res = mp.command_native({
        name = "subprocess",
        playback_only = false,
        capture_stdout = true,
        args = {"powershell", "-NoProfile", "-STA", "-Command", ps}
    })
    if res and res.status == 0 and res.stdout and res.stdout ~= "" then
        local path = res.stdout:gsub("^%s+", ""):gsub("%s+$", "")
        if path ~= "" then
            mp.commandv("sub-add", path, "select")
            local fname = path:match("([^\\/]+)$") or path
            mp.osd_message("Loaded Subtitle: " .. fname, 3.0)
        end
    end
end)
'''
    lua_code = (
        lua_template
        .replace("__RIFE__", VS_RIFE_VERSION)
        .replace("__GPU_NAME__", _esc(plan.gpu_name))
        .replace("__INIT_LOOK__", _esc(initial_look_desc))
        .replace("__CONTENT_TAG__", "Live-Action" if plan.content_type == "live" else "Anime")
        .replace("__SH_FAST__", sh_fast)
        .replace("__SH_BAL__", sh_bal)
        .replace("__SH_HQ__", sh_hq)
        .replace("__NAME_FAST__", name_fast)
        .replace("__NAME_BAL__", name_bal)
        .replace("__NAME_HQ__", name_hq)
        .replace("__INIT_IDX__", str(init_idx))
    )
    lua_path = app_dir / "celscale_potplayer.lua"
    try:
        lua_path.write_text(lua_code, encoding="utf-8")
    except OSError:
        lua_path = Path(tempfile.gettempdir()) / "celscale_potplayer.lua"
        lua_path.write_text(lua_code, encoding="utf-8")
    return lua_path



# --- BFRC real-time playback via MPC-HC (DirectShow) -----------------------
# mpv cannot load DirectShow filters, so on legacy AMD (RX 570) the old
# player never used BFRC at all: "Interp" was mpv display-resample blending
# and auto mode even turned that off. Real Fluid Motion needs a DirectShow
# player with BFRC as a Preferred external filter (official BFRC how-to).
# MPC-HC portable is preconfigured through mpc-hc64.ini (clsid2 source,
# checked 2026-12-25): [Settings] DSVidRen=10 (EVR, BFRC Zero-Copy),
# internal LAV HWAccel=4 (DXVA2 Native), [Filters\x64\NNNN] LoadType=0
# (Prefer). The entry also needs BFRC's CLSID + input media types or
# MPC-HC lists it but never inserts it; the CLSID is read back from the
# registry after CelScale's regsvr32, media types are the common decoder
# output subtypes. RX 570 live behaviour is unverified (no such GPU here).


_BFRC_MEDIA_PAIRS = [
    ("{73646976-0000-0010-8000-00AA00389B71}", "{3231564E-0000-0010-8000-00AA00389B71}"),  # Video/NV12
    ("{73646976-0000-0010-8000-00AA00389B71}", "{32315659-0000-0010-8000-00AA00389B71}"),  # Video/YV12
    ("{73646976-0000-0010-8000-00AA00389B71}", "{30323449-0000-0010-8000-00AA00389B71}"),  # Video/I420
    ("{73646976-0000-0010-8000-00AA00389B71}", "{32595559-0000-0010-8000-00AA00389B71}"),  # Video/YUY2
    ("{73646976-0000-0010-8000-00AA00389B71}", "{30313050-0000-0010-8000-00AA00389B71}"),  # Video/P010
]


def _bfrc_clsid_from_registry(bfrc_dll: Path) -> str:
    """CLSID of the registered BFRC filter, found by its InProcServer32 path."""
    if os.name != "nt":
        return ""
    try:
        import winreg
    except ImportError:
        return ""
    target = str(bfrc_dll.resolve()).lower()
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, r"CLSID") as root:
            i = 0
            while True:
                try:
                    clsid = winreg.EnumKey(root, i)
                except OSError:
                    break
                i += 1
                try:
                    with winreg.OpenKey(root, clsid + r"\InProcServer32") as k:
                        val, _ = winreg.QueryValueEx(k, "")
                    if str(val).strip().strip('"').lower() == target:
                        return clsid
                except OSError:
                    continue
    except OSError:
        pass
    return ""


def _write_mpc_hc_bfrc_ini(mpc_exe: Path, bfrc_dll: Path, clsid: str) -> Path:
    """Merge BFRC keys into mpc-hc64.ini without rewriting the user's file.

    The old implementation re-serialized a parsed dict: comments, blank
    lines, duplicate keys/sections and non-UTF-8 text were all lost.
    This edits only the lines we own and appends what is missing,
    preserving encoding (UTF-16/UTF-8 BOM/ANSI via surrogateescape).
    """
    ini = mpc_exe.with_suffix(".ini")
    raw = ini.read_bytes() if ini.is_file() else b""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding, text = "utf-16", raw.decode("utf-16")
    elif raw.startswith(b"\xef\xbb\xbf"):
        encoding, text = "utf-8-sig", raw.decode("utf-8-sig")
    else:
        encoding, text = "utf-8", raw.decode("utf-8", errors="surrogateescape")
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()

    def section_span(name: str) -> Optional[tuple[int, int]]:
        start = None
        for i, line in enumerate(lines):
            st = line.strip()
            if st.startswith("[") and st.endswith("]"):
                if start is not None:
                    return start, i
                if st[1:-1].strip().lower() == name.lower():
                    start = i
        return (start, len(lines)) if start is not None else None

    def set_key(section: str, key: str, value: str) -> None:
        span = section_span(section)
        if span is None:
            if lines and lines[-1].strip():
                lines.append("")
            lines.append(f"[{section}]")
            lines.append(f"{key}={value}")
            return
        start, end = span
        for i in range(start + 1, end):
            if "=" in lines[i] and lines[i].split("=", 1)[0].strip().lower() == key.lower():
                lines[i] = f"{key}={value}"
                return
        lines.insert(end, f"{key}={value}")

    set_key("Settings", "DSVidRen", "10")  # EVR (BFRC Zero-Copy renderer)
    set_key(r"Internal Filters\LAVVideo\HWAccel", "HWAccel", "4")  # DXVA2 Native

    # Replace our BFRC filter section in place, else append at next index.
    idx = 0
    span = None
    while True:
        span = section_span(rf"Filters\x64\{idx:04d}")
        if span is None:
            break
        body = "\n".join(lines[span[0]:span[1]]).lower()
        if "bluesky" in body:
            break
        idx += 1
        span = None
    entry = [rf"[Filters\x64\{idx:04d}]"]
    entry += [
        "SourceType=1",  # EXTERNAL (by path)
        "Enabled=1",
        "Name=Bluesky Frame Rate Converter",
        f"CLSID={clsid}",
        f"Path={bfrc_dll.resolve()}",
        "LoadType=0",  # Prefer
        "Merit=2097153",
    ]
    n = 0
    for major, sub in _BFRC_MEDIA_PAIRS:
        for prefix in ("org", "mod"):
            entry.append(f"{prefix}{n:04d}={major}")
            entry.append(f"{prefix}{n + 1:04d}={sub}")
        n += 2
    if span is not None:
        lines[span[0]:span[1]] = entry + [""]
    else:
        if lines and lines[-1].strip():
            lines.append("")
        lines += entry

    if raw and not ini.with_suffix(".ini.bak").exists():
        try:
            ini.with_suffix(".ini.bak").write_bytes(raw)
        except OSError:
            pass
    ini.write_bytes((newline.join(lines) + newline).encode(encoding, errors="surrogateescape"))
    return ini


_bfrc_clsid_cache: dict[str, str] = {}


def _bfrc_clsid_cached(bfrc_dll: Path) -> str:
    key = str(bfrc_dll)
    if key not in _bfrc_clsid_cache:
        val = _bfrc_clsid_from_registry(bfrc_dll)
        if val:
            _bfrc_clsid_cache[key] = val
        return val
    return _bfrc_clsid_cache[key]


def bfrc_playback_status(hw: SystemProfile, player_mode: str, gpu_override: int = -1, src_fps: float = 0.0, display_hz: float = 60.0) -> Optional[str]:
    """What Play will actually do re BFRC, for the studio banner.

    Returns "bfrc" (MPC-HC Fluid Motion), "bfrc_unregistered" (Play will
    error, no mpv fallback), or None (mpv path). Mirrors the launch
    conditions so the banner cannot promise mpv Anime4K/interp while
    MPC-HC opens, or vice versa.
    """
    if src_fps and (not bfrc_supports_rates(src_fps, 60) or
                    (player_mode == "auto" and src_fps >= display_hz * 0.98)):
        return None
    if player_mode not in ("auto", "both", "interp_only"):
        return None
    ep = hw.engines
    gpu = hw.get_gpu(gpu_override) if gpu_override >= 0 else hw.get_gpu(hw.best_gpu_index)
    if os.name != "nt" or not is_legacy_amd_bfrc_gpu(gpu):
        return None
    if not (ep.bfrc_dll and ep.mpc_hc_exe):
        return None
    return "bfrc" if _bfrc_clsid_cached(ep.bfrc_dll) else "bfrc_unregistered"


def _spawn_checked(cmd: list[str], log_path: Optional[Path], wait_sec: float = 0.7, env=None) -> tuple[bool, str]:
    """Popen + brief liveness check: an instantly-exiting player (bad
    VO/GPU/shader) is a failure with its stderr tail, not "Playing"."""
    log_fh = None
    try:
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = open(log_path, "wb")
        proc = subprocess.Popen(
            cmd, env=env, stdin=subprocess.DEVNULL,
            stdout=log_fh or subprocess.DEVNULL,
            stderr=subprocess.STDOUT if log_fh else subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
        )
    except Exception as exc:
        if log_fh:
            log_fh.close()
        return False, str(exc)
    deadline = time.monotonic() + wait_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    rc = proc.poll()
    if log_fh:
        log_fh.close()
    if rc is None:
        return True, ""
    tail = ""
    if log_path is not None:
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            tail = " | ".join(tail[-3:])[:400]
        except OSError:
            tail = ""
    return False, f"exited immediately (code {rc})" + (f": {tail}" if tail else "")


def _launch_bfrc_mpc_hc(video_path: Path, hw: SystemProfile, gpu_override: int = -1) -> Optional[tuple[bool, str]]:
    """BFRC playback on legacy AMD; None = not applicable, use mpv path."""
    ep = hw.engines
    # An explicit GPU choice wins: BFRC only on that GPU (auto = best).
    gpu = hw.get_gpu(gpu_override) if gpu_override >= 0 else hw.get_gpu(hw.best_gpu_index)
    if os.name != "nt" or not is_legacy_amd_bfrc_gpu(gpu):
        return None
    if not (ep.bfrc_dll and ep.mpc_hc_exe):
        return None
    clsid = _bfrc_clsid_cached(ep.bfrc_dll)
    if not clsid:
        return False, (
            "BFRC filter is not registered, so MPC-HC cannot load it. "
            "Run Install Engines (or open BlueskyFRCUtil once and register the filter), then play again."
        )
    try:
        _write_mpc_hc_bfrc_ini(ep.mpc_hc_exe, ep.bfrc_dll, clsid)
    except Exception as exc:
        return False, f"MPC-HC BFRC launch failed: {exc}"
    ok, err = _spawn_checked(
        [str(ep.mpc_hc_exe), str(video_path.resolve())],
        ep.mpc_hc_exe.parent / "celscale_mpc_hc_last.log",
    )
    if not ok:
        return False, f"MPC-HC BFRC launch failed: {err}"
    return True, (
        f"Playing [BFRC Fluid Motion] (MPC-HC + Bluesky FRC Prefer, EVR, LAV DXVA2 Native) "
        f"on {gpu.name if gpu else 'AMD GPU'} — verify in MPC-HC Play > Filters / BlueskyFRCUtil Status"
    )


def _mosaic_realtime_ok(ep, video_path, graph, src_fps, cancelled=lambda: False) -> bool:
    """Time decode+mosaic on 90 frames; require 1.2x source rate."""
    if not ep.ffmpeg or src_fps <= 0:
        return False
    cmd = [str(ep.ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error",
           "-i", str(video_path), "-vf", graph, "-frames:v", "90",
           "-progress", "pipe:1", "-nostats", "-an", "-f", "null", "-"]
    try:
        start = time.monotonic()
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                creationflags=CREATE_NO_WINDOW)
        while True:
            if cancelled() or time.monotonic() - start > 60:
                proc.kill()
                proc.communicate()
                return False
            try:
                data,_=proc.communicate(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                continue
        elapsed = time.monotonic() - start
    except OSError:
        return False
    if proc.returncode or elapsed <= 0:
        return False
    frames=max((int(line[6:]) for line in data.splitlines()
                if line.startswith(b"frame=") and line[6:].strip().isdigit()),default=0)
    return frames>0 and frames / elapsed >= src_fps * 1.2


def launch_realtime_player(
    video_path: Path,
    hw: SystemProfile,
    s,
    app_dir: Path,
    src_w: int = 1280,
    src_h: int = 720,
    src_fps: float = 0.0,
    display_hz: float = 60.0,
    duration=0, cancelled=lambda: False,
) -> tuple[bool, str]:
    ep = hw.engines
    if not video_path.is_file():
        return False, f"File not found: {video_path}"
    # Legacy AMD + BFRC: real Fluid Motion via MPC-HC (mpv cannot load
    # DirectShow filters). Upscale-only/lightweight modes stay on mpv.
    bfrc = bfrc_playback_status(hw, s.player_mode, s.gpu_id, src_fps, display_hz)
    if bfrc and (bfrc == "bfrc" or s.player_mode != "auto" or not ep.mpv_exe):
        bfrc_res = _launch_bfrc_mpc_hc(video_path, hw, gpu_override=int(getattr(s, "gpu_id", -1)))
        if bfrc_res is not None and (bfrc_res[0] or s.player_mode != "auto" or not ep.mpv_exe):
            if bfrc_res[0] and (getattr(s,"player_mosaic",False) or getattr(s,"player_temporal",False)):
                return True, bfrc_res[1]+" (MPC-HC: mosaic filter unavailable)"
            return bfrc_res
    if not ep.mpv_exe or not ep.mpv_exe.is_file():
        return False, "mpv_missing"

    p_mode = getattr(s, "player_mode", "auto")
    p_content = getattr(s, "player_content", s.content_type)
    if getattr(s, "auto_player_content", False):
        scene = analyze(ep.ffmpeg, video_path, duration, cancelled)
        if scene:
            p_content = scene.kind
    p_plan = resolve_effective_player_plan(
        hw, content_type=p_content, gpu_override=s.gpu_id,
        player_mode=p_mode, src_w=src_w, src_h=src_h, src_fps=src_fps, display_hz=display_hz,
    )
    if p_plan.shader_tier != "off":
        # Downgrade the label to the tier whose full shader set exists.
        p_plan.shader_tier = anime4k_effective_tier(ep.anime4k_dir, p_plan.shader_tier)
    shaders = _pick_anime4k_shaders(ep.anime4k_dir, p_plan.shader_tier)

    sh_mode = getattr(s, "player_sharpen_mode", "off")
    sh_amt = float(getattr(s, "player_sharpen_amt", 0.0))
    br = float(getattr(s, "player_brightness", 0.0))
    ct = float(getattr(s, "player_contrast", 1.0))
    sat = float(getattr(s, "player_saturation", 1.0))
    gm = float(getattr(s, "player_gamma", 1.0))

    look_parts: list[str] = []
    if sh_mode != "off" and sh_amt > 0.01:
        look_parts.append(f"{sh_mode.upper()} {sh_amt:.2f}")
    if abs(ct - 1.0) > 0.005:
        look_parts.append(f"C:{ct:.2f}")
    if abs(sat - 1.0) > 0.005:
        look_parts.append(f"S:{sat:.2f}")
    if abs(br) > 0.005:
        look_parts.append(f"B:{br:+.2f}")
    if abs(gm - 1.0) > 0.005:
        look_parts.append(f"G:{gm:.2f}")
    look_desc = ", ".join(look_parts) if look_parts else "Neutral (Off)"

    mosaic = []
    if getattr(s,"player_mosaic",False):
        graph = mosaic_filter(src_w,src_h,True)
        if graph != "null" and not _mosaic_realtime_ok(ep, video_path, graph, src_fps, cancelled):
            # The lavfi mosaic graph is CPU-heavy (erosion chains +
            # large avgblur) and forces hwdec off. Measured on a slow
            # VM it runs 9-17 fps; never attach it to playback without
            # proving this machine sustains the source rate.
            look_desc += " + Mosaic off (too slow for realtime on this PC)"
            graph = "null"
        if graph != "null":
            mosaic = [f"--vf-add=@cs_mosaic:lavfi=graph=%{len(graph.encode())}%{graph}"]
            look_desc += " + Mosaic smoothing"
    input_conf = _ensure_mpv_input_conf(app_dir)
    lua_script = _ensure_mpv_potplayer_lua(app_dir, ep.anime4k_dir, p_plan, look_desc)

    cmd = [
        str(ep.mpv_exe),
        "--no-config",
        f"--input-conf={input_conf}",
        f"--script={lua_script}",
        f"--vo={p_plan.vo}",
        f"--gpu-api={p_plan.gpu_api}",
        f"--hwdec={p_plan.hwdec if not mosaic else 'no'}",
        "--osc=yes",
        "--osd-level=1",
        "--osd-font=Malgun Gothic",
        "--volume-max=200",
        "--sub-auto=fuzzy",
        "--sub-ass=yes",
        "--sub-ass-override=no",
        "--embeddedfonts=yes",
        "--sub-codepage=cp949",
        "--sub-font=Malgun Gothic",
        "--slang=kor,ko,eng,en",
        "--alang=jpn,ja,kor,ko,eng,en",
        "--keep-open=yes",
        "--force-window=immediate",
        f"--title=CelScale Player ({p_plan.mode_label_en}) - {video_path.name}",
    ]
    if len(hw.gpus) > 1 and p_plan.gpu_name and p_plan.gpu_name != "CPU Software":
        # Actually render on the planned GPU (name-matched by mpv);
        # single-GPU systems skip this so a WMI/Vulkan name mismatch
        # cannot break the only display path.
        if p_plan.gpu_api == "vulkan":
            cmd.append(f"--vulkan-device={p_plan.gpu_name}")
        elif p_plan.gpu_api == "d3d11":
            cmd.append(f"--d3d11-adapter={p_plan.gpu_name}")
    if p_plan.live_hq_scaler:
        cmd += [
            "--scale=ewa_lanczossharp",
            "--cscale=ewa_lanczossharp",
            "--dscale=mitchell",
            "--sigmoid-upscaling=yes",
            "--deband=yes",
        ]
    if p_plan.interpolation:
        cmd += ["--video-sync=display-resample", "--interpolation=yes", f"--tscale={p_plan.tscale}"]
    if shaders and p_mode == "auto" and p_plan.shader_tier in ("balanced", "hq"):
        cmd.append("--deband=yes")
    if shaders:
        sep = ";" if os.name == "nt" else ":"
        cmd.append("--glsl-shaders=" + sep.join(str(p.resolve()) for p in shaders))

    if abs(br) > 0.005:
        cmd.append(f"--brightness={int(round(br * 100.0))}")
    if abs(ct - 1.0) > 0.005:
        cmd.append(f"--contrast={int(round((ct - 1.0) * 100.0))}")
    if abs(sat - 1.0) > 0.005:
        cmd.append(f"--saturation={int(round((sat - 1.0) * 100.0))}")
    if abs(gm - 1.0) > 0.005:
        cmd.append(f"--gamma={int(round((gm - 1.0) * 100.0))}")
    if sh_mode != "off" and sh_amt > 0.01:
        cmd.append(f"--sharpen={min(1.0, sh_amt):.2f}")

    temporal = getattr(s,"player_temporal",False)
    probe = None
    if p_mode == "auto" or p_plan.interpolation:
        probe = realtime_probe(hw, p_plan.gpu_index, app_dir, video_path, src_fps, display_hz, cancelled, mosaic, temporal=temporal)
        if temporal and not probe and not cancelled():
            probe = realtime_probe(hw, p_plan.gpu_index, app_dir, video_path, src_fps, display_hz, cancelled, mosaic)
    if cancelled():
        return False, "Canceled"
    log = app_dir / "celscale_mpv_last.log"
    if probe:
        vf, env, label = probe
        ai_cmd = [a for a in cmd if not a.startswith(("--hwdec=", "--video-sync=", "--interpolation=", "--tscale="))]
        ai_cmd += ["--hwdec=no", "--interpolation=no", vf, *mosaic, str(video_path.resolve())]
        ok, err = _spawn_checked(ai_cmd, log, env=env)
        if not ok:
            probe = None
    if not probe:
        ok, err = _spawn_checked(cmd + mosaic + [str(video_path.resolve())], log)
    if not ok:
        return False, f"mpv launch failed: {err}"
    try:
        if p_plan.live_hq_scaler:
            up_info = "Live-Action EWA LanczosSharp + Deband"
        elif shaders:
            up_info = f"Anime4K {p_plan.shader_tier.upper()} ({len(shaders)})"
            if "--deband=yes" in cmd:
                up_info += " + Deband"
        else:
            up_info = "Standard Scaler"
        interp_desc = probe[2] if probe else ("display-resample" if p_plan.interpolation else "off")
        if temporal and (not probe or not probe[2].startswith("Temporal + ")):
            interp_desc += " (temporal recovery inactive)"
        return True, f"Playing [{p_plan.mode_label_en}] ({p_plan.vo}/{p_plan.gpu_api}, {up_info}, Interp={interp_desc}, Look={look_desc}) on {p_plan.gpu_name}"
    except Exception as exc:
        return False, str(exc)


def register_windows_file_associations(app_version: str, assets_dir: Path, video_exts: set[str]) -> tuple[bool, str]:
    if os.name != "nt":
        return False, "Windows only."
    import winreg

    if getattr(sys, "frozen", False):
        cmd_str = f'"{sys.executable}" "%1"'
        icon_str = f'"{sys.executable}",0'
    else:
        studio_py = Path(__file__).resolve().parent / "celscale_studio.py"
        cmd_str = f'"{sys.executable}" "{studio_py}" "%1"'
        ico = assets_dir / "celscale_icon.ico"
        icon_str = f'"{ico}"' if ico.is_file() else f'"{sys.executable}",0'

    prog_id = "CelScale.Video"
    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{prog_id}") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, f"CelScale Video (v{app_version})")
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{prog_id}\DefaultIcon") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, icon_str)
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{prog_id}\shell\open\command") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, cmd_str)

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\Classes\Applications\CelScale.exe\shell\open\command") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, cmd_str)
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\Classes\Applications\CelScale.exe\SupportedTypes") as k:
            for ext in sorted(video_exts):
                winreg.SetValueEx(k, ext, 0, winreg.REG_SZ, "")

        for ext in sorted(video_exts):
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{ext}\OpenWithProgids") as k:
                winreg.SetValueEx(k, prog_id, 0, winreg.REG_NONE, b"")
        return True, "OK"
    except Exception as exc:
        return False, str(exc)


def unregister_windows_file_associations(video_exts: set[str]) -> tuple[bool, str]:
    if os.name != "nt":
        return False, "Windows only."
    import winreg

    prog_id = "CelScale.Video"
    try:
        for ext in sorted(video_exts):
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{ext}\OpenWithProgids", 0, winreg.KEY_SET_VALUE) as k:
                    winreg.DeleteValue(k, prog_id)
            except OSError:
                pass
        for sub in (
            rf"Software\Classes\{prog_id}\shell\open\command",
            rf"Software\Classes\{prog_id}\shell\open",
            rf"Software\Classes\{prog_id}\shell",
            rf"Software\Classes\{prog_id}\DefaultIcon",
            rf"Software\Classes\{prog_id}",
        ):
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)
            except OSError:
                pass
        return True, "OK"
    except Exception as exc:
        return False, str(exc)