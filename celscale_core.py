from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QObject, QThread, Signal

from celscale_hw_advisor import (
    CREATE_NO_WINDOW,
    AutoRouteDecision,
    CPUProfile,
    EngineInventory,
    GPUDevice,
    PlayerPlan,
    SystemProfile,
    choose_optimal_player_plan,
    choose_optimal_route,
    discover_engine_inventory,
    gpu_priority,
    is_legacy_amd_bfrc_gpu,
    probe_system_profile,
)
from celscale_i18n import APP_VERSION, APP_VERSION_FULL, I18N
from celscale_installer import (
    BaseEngineInstallerThread,
    get_missing_recommended_engines as _get_missing_recommended_engines_impl,
    install_bfrc_from_archive as _install_bfrc_from_archive_impl,
)
from celscale_mosaic import mosaic_filter
from celscale_temporal import filter_script, source_script
from celscale_adaptive import vs_providers
from celscale_adaptive import VS_RIFE_VERSION, analyze, auto_look, route_score
from celscale_player import (
    EffectivePlayerPlan,
    launch_realtime_player as _launch_realtime_player_impl,
    register_windows_file_associations as _register_windows_file_associations_impl,
    resolve_effective_player_plan,
    unregister_windows_file_associations as _unregister_windows_file_associations_impl,
)

VIDEO_EXTS = {
    ".mkv", ".mp4", ".avi", ".mov", ".m4v", ".webm", ".ts", ".m2ts",
    ".mts", ".wmv", ".flv", ".asf", ".mpg", ".mpeg", ".mpe", ".mpv",
    ".3gp", ".3g2", ".ogv", ".ogg", ".vob", ".rm", ".rmvb", ".divx",
    ".f4v", ".swf", ".mxf", ".gxf", ".nut", ".dv", ".tod", ".mod",
    ".vro", ".dvr-ms", ".wtv", ".ogm", ".qt", ".amv", ".m2v", ".m4p",
    ".mp2", ".mpa", ".m1v", ".m2p", ".ps", ".tp", ".trp", ".rec",
    ".strm", ".pls", ".ivf", ".vp6", ".h264", ".h265", ".hevc", ".av1",
    ".264", ".265", ".y4m", ".gifv", ".mng", ".wm", ".asx",
}
MP4_SAFE_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac"}

BASE_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent



def _rife_ov_multi(out_fps: float, in_fps: float) -> int:
    """NVEncC rife-ov fps= path is broken upstream (m_prevYuv never
    allocated, NVEncFilterRifeOV.cpp:239, verified 2026-12-25).
    Use integer multi instead: for ratio p/q use multi=p, then ffmpeg
    fps= decimates exactly (23.976->59.94 = 5/2, multi=5 -> 119.88,
    fps filter picks every 2nd frame, exact timestamps)."""
    from fractions import Fraction
    ratio = Fraction(out_fps / max(0.5, in_fps)).limit_denominator(16)
    multi = max(2, ratio.numerator)
    while multi < ratio:
        multi += ratio.numerator
    return min(multi, 10)

def _resolve_app_data_dir() -> Path:
    cand = BASE_DIR / "app"
    try:
        cand.mkdir(parents=True, exist_ok=True)
        probe = cand / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return cand
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "CelScale_app"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


APP_DIR = _resolve_app_data_dir()
BIN_DIR = APP_DIR / "bin"
ASSETS_DIR = APP_DIR / "assets"
STATE_FILENAME = "celscale_hw_state.json"

HardwareInfo = SystemProfile


# ---------------------------------------------------------------------------
# Wrappers (Player, Shell Associations & Engine Installer)
# ---------------------------------------------------------------------------
def launch_realtime_player(
    video_path: Path,
    hw: SystemProfile,
    s: JobSettings,
    src_w: int = 1280,
    src_h: int = 720,
    src_fps: float = 0.0,
    display_hz: float = 60.0,
    duration=0, cancelled=lambda: False,
) -> tuple[bool, str]:
    return _launch_realtime_player_impl(video_path, hw, s, APP_DIR, src_w=src_w, src_h=src_h,
                                        src_fps=src_fps, display_hz=display_hz, duration=duration, cancelled=cancelled)


def register_windows_file_associations() -> tuple[bool, str]:
    return _register_windows_file_associations_impl(APP_VERSION, ASSETS_DIR, VIDEO_EXTS)


def unregister_windows_file_associations() -> tuple[bool, str]:
    return _unregister_windows_file_associations_impl(VIDEO_EXTS)


def get_missing_recommended_engines(
    hw: Optional[SystemProfile],
    ep_override: Optional[EngineInventory] = None,
) -> list[str]:
    return _get_missing_recommended_engines_impl(hw, BIN_DIR, APP_DIR, ep_override=ep_override)


def install_bfrc_archive(archive_path: Path) -> tuple[bool, str]:
    return _install_bfrc_from_archive_impl(archive_path, BIN_DIR)


class EngineInstallerThread(BaseEngineInstallerThread):
    def __init__(self, hw: Optional[SystemProfile] = None, parent: Optional[QObject] = None) -> None:
        super().__init__(hw, BIN_DIR, APP_DIR, parent=parent)


# ---------------------------------------------------------------------------
# Pure Utilities, Dynamic Chunking, Hardware State & Junk Cleanup
# ---------------------------------------------------------------------------
def safe_even(val: float) -> int:
    return max(2, int(round(val / 2.0)) * 2)


def parse_fraction(raw: str) -> float:
    if not raw:
        return 0.0
    if "/" in raw:
        num_s, den_s = raw.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            return num / den if den != 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0


def fmt_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def fmt_size_mb(mb: float) -> str:
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    if mb < 1.0 and mb > 0.0:
        return f"{mb:.2f} MB"
    return f"{mb:.0f} MB"


def _path_size_bytes(p: Path) -> int:
    if p.is_file():
        try:
            return p.stat().st_size
        except OSError:
            return 0
    total = 0
    try:
        for child in p.rglob("*"):
            if child.is_file():
                try:
                    total += child.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve_work_root(custom_work_dir: str) -> Path:
    if custom_work_dir.strip():
        cand = Path(custom_work_dir.strip())
        try:
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        except OSError:
            pass
    default_work = APP_DIR / "work"
    try:
        default_work.mkdir(parents=True, exist_ok=True)
        probe = default_work / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return default_work
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "CelScale_work"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def measure_reusable_chunks_mb(custom_work_dir: str = "") -> float:
    roots: list[Path] = []
    for cand in (
        Path(custom_work_dir.strip()) if custom_work_dir.strip() else None,
        APP_DIR / "work",
        Path(tempfile.gettempdir()) / "CelScale_work",
    ):
        if cand is not None and cand.is_dir():
            if not any(cand.resolve() == r.resolve() for r in roots):
                roots.append(cand)

    total_bytes = 0
    for root in roots:
        for jdir in root.glob("job_*"):
            if not jdir.is_dir():
                continue
            for sub_name in ("src_chunks", "enc_chunks"):
                sub = jdir / sub_name
                if sub.is_dir():
                    total_bytes += _path_size_bytes(sub)
    return total_bytes / (1024.0 * 1024.0)


def compute_optimal_chunk_sec(
    info: MediaInfo,
    out_w: int,
    out_h: int,
    out_fps: float,
    work_root: Path,
    hw_base_sec: int,
    manual_chunk_sec: int,
) -> int:
    if manual_chunk_sec > 0:
        return max(8, manual_chunk_sec)

    fps = max(1.0, out_fps)
    frame_cap_sec = 3600.0 / fps

    # Anime PNG frames are ~0.2-0.4 bytes/pixel; 0.35 is a safe middle.
    # Peak = output frames + smaller source frames coexisting (~1.5x).
    est_mb_per_frame = max(0.15, (out_w * out_h * 0.35) / (1024.0 * 1024.0))
    peak_mb_per_sec = est_mb_per_frame * fps * 1.5
    try:
        free_mb = shutil.disk_usage(work_root).free / (1024.0 * 1024.0)
    except OSError:
        free_mb = 40960.0
    budget_mb = min(12288.0, max(1024.0, free_mb * 0.5))
    disk_cap_sec = budget_mb / max(1.0, peak_mb_per_sec)

    ideal_sec = min(float(max(30, hw_base_sec)), frame_cap_sec, disk_cap_sec)
    # Keep chunks >=30s unless disk is truly tight.
    if disk_cap_sec >= 30.0:
        ideal_sec = max(30.0, ideal_sec)
    ideal_sec = max(8.0, min(60.0, ideal_sec))

    if info.duration > ideal_sec:
        n_chunks = max(1, int(math.ceil(info.duration / ideal_sec)))
        balanced_sec = info.duration / n_chunks
        return max(8, int(math.ceil(balanced_sec)))
    if info.duration > 0:
        return max(8, int(math.ceil(info.duration)))
    return max(8, int(round(ideal_sec)))


def resolve_state_file() -> Path:
    primary = APP_DIR / STATE_FILENAME
    try:
        if primary.exists():
            with primary.open("a", encoding="utf-8"):
                pass
            return primary
        probe = APP_DIR / ".state_write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return primary
    except OSError:
        return Path(tempfile.gettempdir()) / STATE_FILENAME


def compute_hw_fingerprint(hw: SystemProfile) -> dict:
    gpu_sigs = [f"{g.vendor}:{g.arch_tier}:{g.name.strip()}:{g.vram_mb // 512}" for g in hw.gpus]
    vendors = sorted({g.vendor for g in hw.gpus if g.vendor != "unknown"})
    raw = f"{hw.cpu.name.strip()}|{hw.cpu.physical_cores}|{int(round(hw.cpu.ram_gb))}|{'|'.join(gpu_sigs)}"
    fp = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return {
        "hw_fingerprint": fp,
        "cpu_name": hw.cpu.name,
        "ram_gb": hw.cpu.ram_gb,
        "gpu_names": [g.name for g in hw.gpus],
        "vendors": vendors,
        "tier_label": hw.tier_label,
    }


def load_hw_state() -> dict:
    path = resolve_state_file()
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("auto_sync_engines", True)
                return data
        except Exception:
            pass
    return {"auto_sync_engines": True}


def save_hw_state(state: dict) -> None:
    path = resolve_state_file()
    try:
        path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def _is_celscale_job_dir(jdir: Path) -> bool:
    """Only dirs this app created: job_<10-hex hash> holding chunk state."""
    if not re.fullmatch(r"job_[0-9a-f]{10}", jdir.name):
        return False
    return any((jdir / name).exists() for name in ("src_chunks", "enc_chunks", "manifest.json"))


def cleanup_work_junk(
    custom_work_dir: str = "",
    keep_resume_chunks: bool = False,
    clean_downloads: bool = True,
) -> tuple[int, float]:
    removed_items = 0
    freed_bytes = 0

    # (root, owned): APP/temp roots are CelScale's own; a user-chosen work
    # dir may be a general folder, so there only files/dirs matching this
    # app's exact creation patterns are touched, never broad job_*/zd_*.
    roots: list[tuple[Path, bool]] = []
    owned_cands = (APP_DIR / "work", Path(tempfile.gettempdir()) / "CelScale_work")
    custom = Path(custom_work_dir.strip()) if custom_work_dir.strip() else None
    if custom is not None and custom.is_dir():
        try:
            cres = custom.resolve()
        except OSError:
            cres = custom
        dangerous = (
            cres == Path(cres.anchor)
            or cres == Path.home().resolve()
            or cres in {BASE_DIR.resolve(), APP_DIR.resolve()}
            or len(cres.parts) <= 1
        )
        if not dangerous and not any(cres == c.resolve() for c in owned_cands if c.is_dir()):
            roots.append((custom, False))
    for cand in owned_cands:
        if cand.is_dir() and not any(cand.resolve() == r.resolve() for r, _ in roots):
            roots.append((cand, True))

    # Exact names this app creates: zd_<enc>_<pid>_<ts>.mkv etc.
    strict_temp_res = tuple(re.compile(pat) for pat in (
        r"zd_[A-Za-z0-9_]+_\d+_\d+\.mkv",
        r"vs_out_\d+_\d+\.mkv",
        r"nv_direct_\d+_\d+\.mkv",
        r"celscale_pipe_\d+_\d+\.vpy",
        r"celscale_bfrc_\d+_\d+\.avs",
    ))
    owned_temp_patterns = (
        "zd_*.mkv", "vs_out_*.mkv", "nv_direct_*.mkv",
        "celscale_pipe_*.vpy", "celscale_bfrc_*.avs", ".write_test",
    )
    for root, owned in roots:
        if owned:
            temp_files = [f for pat in owned_temp_patterns for f in root.glob(pat)]
        else:
            temp_files = [f for f in root.iterdir()
                          if f.is_file() and any(rx.fullmatch(f.name) for rx in strict_temp_res)]
        for f in temp_files:
            if f.is_file():
                sz = _path_size_bytes(f)
                try:
                    f.unlink(missing_ok=True)
                    freed_bytes += sz
                    removed_items += 1
                except OSError:
                    pass
        for jdir in root.glob("job_*"):
            if not jdir.is_dir() or not _is_celscale_job_dir(jdir):
                continue
            if not keep_resume_chunks:
                sz = _path_size_bytes(jdir)
                shutil.rmtree(jdir, ignore_errors=True)
                if not jdir.exists():
                    freed_bytes += sz
                    removed_items += 1
            else:
                for png_sub in ("f_in", "f_rife", "f_up"):
                    sub = jdir / png_sub
                    if sub.is_dir():
                        sz = _path_size_bytes(sub)
                        shutil.rmtree(sub, ignore_errors=True)
                        if not sub.exists():
                            freed_bytes += sz
                            removed_items += 1

    if clean_downloads:
        dl_dir = BIN_DIR / "_downloads"
        lock = dl_dir / ".installing"
        lock_fresh = lock.is_file() and (time.time() - lock.stat().st_mtime) < 7200
        if dl_dir.is_dir() and not lock_fresh:
            sz = _path_size_bytes(dl_dir)
            shutil.rmtree(dl_dir, ignore_errors=True)
            if not dl_dir.exists():
                freed_bytes += sz
                removed_items += 1

    return removed_items, freed_bytes / (1024.0 * 1024.0)


def run_cmd(args: list[str], timeout: int = 30) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=CREATE_NO_WINDOW,
        )
        return proc.returncode, proc.stdout or ""
    except Exception as exc:
        return -1, str(exc)


def probe_hardware() -> SystemProfile:
    return probe_system_profile(BIN_DIR, APP_DIR)


@dataclass
class MediaInfo:
    path: Path
    width: int = 1280
    height: int = 720
    fps: float = 23.976
    duration: float = 0.0
    file_size_bytes: int = 0
    audio_kbps: float = 192.0
    audio_codecs: list[str] = field(default_factory=list)
    video_codec: str = ""
    pix_fmt: str = ""
    valid: bool = False
    video_duration: float = 0.0


@dataclass
class JobSettings:
    content_type: str = "anime"
    strategy: str = "auto"
    res_preset: str = "1080p"
    custom_w: int = 1920
    custom_h: int = 1080
    fps_preset: str = "48"
    custom_fps: float = 48.0
    container: str = "mkv"
    size_mode: str = "target"
    target_value: float = 500.0
    size_unit: str = "MB"
    action_safe_cq: bool = False
    vmaf_auto: bool = True
    vmaf_target: float = 95.0
    manual_cq: int = 30
    codec: str = "auto"
    use_10bit: bool = True
    # Encoder look & color filters
    denoise_level: str = "off"
    sharpen_mode: str = "off"
    sharpen_amt: float = 0.25
    brightness: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    gamma: float = 1.0
    # Player settings & independent look filters
    player_content: str = "anime"  # anime | live
    player_mode: str = "auto"
    player_denoise_level: str = "off"
    player_sharpen_mode: str = "off"
    player_sharpen_amt: float = 0.0
    player_brightness: float = 0.0
    player_contrast: float = 1.0
    player_saturation: float = 1.0
    player_gamma: float = 1.0
    # Engine & paths
    pipeline_mode: str = "auto"
    encoder_choice: str = "auto"
    upscaler: str = "auto"
    rife_model: str = ""
    cugan_denoise: int = 0
    gpu_id: int = -1
    tile_size: int = -1
    chunk_sec: int = 0
    keep_resume: bool = False
    mosaic: bool = False
    subtitle_remove: bool = False
    subtitle_lang: str = "auto"  # auto|en|ko|ja|zh
    subtitle_translate_to: str = ""  # ""|ko|en|ja|zh
    player_mosaic: bool = False
    temporal: bool = False
    dpir: bool = False
    player_temporal: bool = False
    auto_filters: bool = False
    auto_content: bool = False
    auto_player_content: bool = False
    output_dir: str = ""
    work_dir: str = ""


@dataclass
class EncodePlan:
    rate_mode: str
    codec: str
    encoder: str
    use_10bit: bool
    use_uhq: bool
    cq_value: int
    video_kbps: int
    target_mb: float
    est_low_mb: float
    est_high_mb: float
    route: AutoRouteDecision
    vce_device: Optional[int] = None





def interpolation_name(backend: str, model: str = "", lang: str = "en") -> str:
    provider = {"vsmlrt_trt": "TensorRT", "vsmlrt_dml": "DirectML",
                "vsmlrt_ov": "OpenVINO"}.get(backend)
    if provider:
        return f"RIFE v{VS_RIFE_VERSION} · {provider}"
    if backend == "rife_ncnn":
        return f"{model or 'RIFE'} · Vulkan NCNN"
    return {
        "off": "사용 안 함" if lang == "ko" else "Off",
        "bfrc_afm": "Bluesky FRC · AMD Fluid Motion",
        "vce_frc": "AMD FRC · VCEEncC",
        "nvvfx_framegen": "NVIDIA VFX Frame Generation",
        "nvencc_fruc": "NVIDIA FRUC",
        "minterpolate": "FFmpeg minterpolate · CPU",
        "cpu": "FFmpeg minterpolate · CPU",
    }.get(backend, backend)


@dataclass(frozen=True)
class EnginePath:
    interpolation: str
    model: str
    upscale: str
    encoder: str
    codec: str
    tenbit: bool

    def summary(self, lang="en"):
        up = {"lanczos": "Lanczos", "ngx_vsr": "RTX VSR", "anime4k_shader": "Anime4K",
              "realesrgan": "RealESRGAN", "realcugan": "RealCUGAN", "anime4k": "Anime4K",
              "off": "원본 크기" if lang == "ko" else "Source size"}.get(self.upscale, self.upscale)
        return (f"{interpolation_name(self.interpolation, self.model, lang)} → "
                f"{up} → {self.encoder} ({self.codec.upper()} "
                f"{10 if self.tenbit else 8}-bit)")


@dataclass
class CalibrationResult:
    settings_sig: str
    cq: int
    video_kbps: float
    est_total_mb: float
    vmaf_score: Optional[float] = None


# ---------------------------------------------------------------------------
# Media Probing & Filter Chain Builders (FFmpeg + Rigaya GPU VPP)
# ---------------------------------------------------------------------------
def probe_media(path: Path, ffprobe: Optional[Path]) -> MediaInfo:
    info = MediaInfo(path=path)
    try:
        info.file_size_bytes = path.stat().st_size
    except OSError:
        return info
    if not ffprobe or not ffprobe.is_file():
        return info

    rc, out = run_cmd(
        [
            str(ffprobe), "-v", "error",
            "-show_entries", "format=duration,size",
            "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,bit_rate,pix_fmt,duration",
            "-show_entries", "stream_disposition=attached_pic",
            "-of", "json", str(path),
        ],
        timeout=20,
    )
    if rc != 0:
        return info
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return info

    info.duration = float(data.get("format", {}).get("duration") or 0.0)
    audio_bps_sum = 0.0
    for st in data.get("streams", []):
        ctype = st.get("codec_type")
        # Attached pictures (cover art) are video streams to ffprobe but
        # are not the movie; never let one become the probed video.
        if ctype == "video" and int((st.get("disposition") or {}).get("attached_pic") or 0):
            continue
        if ctype == "video" and not info.valid:
            w, h = int(st.get("width") or 0), int(st.get("height") or 0)
            if w > 0 and h > 0:
                info.width, info.height = w, h
                fps = parse_fraction(str(st.get("avg_frame_rate") or ""))
                if fps <= 0.1 or fps > 240:
                    fps = parse_fraction(str(st.get("r_frame_rate") or ""))
                info.fps = fps if 0.5 < fps <= 240 else 23.976
                info.video_codec = str(st.get("codec_name") or "")
                if st.get("duration") not in (None, "N/A", ""):
                    info.video_duration = float(st["duration"])
                info.pix_fmt = str(st.get("pix_fmt") or "")
                info.valid = True
        elif ctype == "audio":
            ac = str(st.get("codec_name") or "").lower()
            if ac:
                info.audio_codecs.append(ac)
            br = float(st.get("bit_rate") or 0.0)
            audio_bps_sum += br if br > 0 else 192_000.0
    if audio_bps_sum > 0:
        info.audio_kbps = audio_bps_sum / 1000.0
    elif not info.audio_codecs:
        info.audio_kbps = 0.0  # silent file: reserve nothing for audio
    return info


def build_look_filters(s: JobSettings, ep: EngineInventory, *, scope: str = "encode") -> list[str]:
    if scope == "player":
        dn = s.player_denoise_level
        sh_mode = s.player_sharpen_mode
        sh_amt = s.player_sharpen_amt
        br = s.player_brightness
        ct = s.player_contrast
        sat = s.player_saturation
        gm = s.player_gamma
    else:
        dn = s.denoise_level
        sh_mode = s.sharpen_mode
        sh_amt = s.sharpen_amt
        br = s.brightness
        ct = s.contrast
        sat = s.saturation
        gm = s.gamma

    filters: list[str] = []
    if dn == "light":
        filters.append("hqdn3d=1.0:1.0:2.0:2.0")
    elif dn == "med":
        filters.append("hqdn3d=2.2:1.6:3.5:2.5")

    eq_parts: list[str] = []
    if abs(br) > 0.005:
        eq_parts.append(f"brightness={br:.3f}")
    if abs(ct - 1.0) > 0.005:
        eq_parts.append(f"contrast={ct:.3f}")
    if abs(sat - 1.0) > 0.005:
        eq_parts.append(f"saturation={sat:.3f}")
    if abs(gm - 1.0) > 0.005:
        eq_parts.append(f"gamma={gm:.3f}")
    if eq_parts:
        filters.append("eq=" + ":".join(eq_parts))

    if sh_mode == "cas" and sh_amt > 0.01:
        amt = max(0.0, min(1.0, sh_amt))
        if ep.ffmpeg_has_cas:
            filters.append(f"cas=strength={amt:.2f}")
        else:
            filters.append(f"unsharp=5:5:{amt * 1.4:.2f}:5:5:0.0")
    elif sh_mode == "unsharp" and sh_amt > 0.01:
        la = max(0.05, min(2.5, sh_amt * 2.0))
        filters.append(f"unsharp=5:5:{la:.2f}:5:5:0.0")
    return filters


def build_rigaya_look_args(s: JobSettings, enc: str, ep: EngineInventory) -> list[str]:
    args: list[str] = []
    if s.denoise_level == "light":
        args += ["--vpp-pmd", "apply_count=1,strength=40,threshold=40"]
    elif s.denoise_level == "med":
        args += ["--vpp-pmd", "apply_count=2,strength=75,threshold=75"]

    tw_parts: list[str] = []
    if abs(s.brightness) > 0.005:
        tw_parts.append(f"brightness={s.brightness:.3f}")
    if abs(s.contrast - 1.0) > 0.005:
        tw_parts.append(f"contrast={s.contrast:.3f}")
    if abs(s.saturation - 1.0) > 0.005:
        tw_parts.append(f"saturation={s.saturation:.3f}")
    if abs(s.gamma - 1.0) > 0.005:
        tw_parts.append(f"gamma={s.gamma:.3f}")
    if tw_parts:
        args += ["--vpp-tweak", ",".join(tw_parts)]

    has_cas = (
        (enc == "nvencc" and ep.nvencc_has_cas)
        or (enc == "qsvenc" and ep.qsvenc_has_cas)
        or (enc == "vceenc" and ep.vceenc_has_cas)
    )
    if s.sharpen_mode == "cas" and s.sharpen_amt > 0.01:
        amt = max(0.0, min(1.0, s.sharpen_amt))
        if has_cas:
            args += ["--vpp-cas", f"sharpness={amt:.2f}"]  # rigaya param name (ffmpeg cas uses strength=)
        else:
            args += ["--vpp-unsharp", f"radius=3,weight={amt * 1.4:.2f},threshold=8"]
    elif s.sharpen_mode == "unsharp" and s.sharpen_amt > 0.01:
        args += ["--vpp-unsharp", f"radius=3,weight={max(0.05, min(2.5, s.sharpen_amt * 2.0)):.2f},threshold=8"]
    return args


def build_full_vf(
    out_w: int,
    out_h: int,
    s: JobSettings,
    ep: EngineInventory,
    out_fps: Optional[float] = None,
    src_fps: Optional[float] = None,
    skip_scale: bool = False,
    *,
    scope: str = "encode",
    include_look: bool = True,
) -> str:
    parts: list[str] = []
    if not skip_scale:
        parts.append(f"scale={out_w}:{out_h}:flags=lanczos")
    if out_fps is not None and src_fps is not None and abs(out_fps - src_fps) > 0.5 and s.fps_preset != "off":
        parts.append(f"fps={out_fps:.4f}")
    if (s.player_mosaic if scope=="player" else s.mosaic):
        parts.append(mosaic_filter(out_w, out_h, s.use_10bit))
    if include_look:
        parts.extend(build_look_filters(s, ep, scope=scope))
    return ",".join(parts) if parts else "null"


# ---------------------------------------------------------------------------
# Resolution, FPS, Autonomous Plan & Encoder Flag Builders
# ---------------------------------------------------------------------------
BPP_TABLE = {
    ("anime", "av1"): (0.018, 0.032, 0.055),
    ("anime", "hevc"): (0.026, 0.048, 0.078),
    ("anime", "h264"): (0.050, 0.088, 0.145),
    ("live", "av1"): (0.032, 0.055, 0.095),
    ("live", "hevc"): (0.045, 0.078, 0.130),
    ("live", "h264"): (0.080, 0.135, 0.220),
}


def cq_bounds(enc: str, codec: str) -> tuple[int, int]:
    if enc == "nvencc" or enc.endswith("_nvenc"):
        return (16, 48) if codec == "av1" else (15, 44)
    if enc == "libsvtav1":
        return (18, 52)
    if enc in {"qsvenc", "vceenc"} or enc.endswith("_qsv") or enc.endswith("_amf"):
        return (16, 46)
    return (14, 38)


def calibrated_cq(content_type: str, codec: str, enc: str) -> int:
    is_anime = content_type == "anime"
    if enc == "nvencc" or enc.endswith("_nvenc"):
        if codec == "av1":
            return 33 if is_anime else 29
        if codec == "hevc":
            return 27 if is_anime else 24
        return 23 if is_anime else 21
    if enc in {"qsvenc", "vceenc"} or enc.endswith("_qsv") or enc.endswith("_amf"):
        if codec == "av1":
            return 32 if is_anime else 28
        if codec == "hevc":
            return 26 if is_anime else 23
        return 22 if is_anime else 20
    if codec == "av1":
        return 27 if is_anime else 24
    if codec == "hevc":
        return 22 if is_anime else 20
    return 20 if is_anime else 18


def compute_output_dims(in_w: int, in_h: int, s: JobSettings) -> tuple[int, int]:
    in_w, in_h = max(2, in_w), max(2, in_h)
    portrait = in_h > in_w
    if s.res_preset == "source":
        return safe_even(in_w), safe_even(in_h)
    if s.res_preset == "2x":
        return safe_even(in_w * 2), safe_even(in_h * 2)
    box_map = {"1080p": (1920, 1080), "1440p": (2560, 1440), "4K": (3840, 2160)}
    if s.res_preset in box_map:
        bw, bh = box_map[s.res_preset]
        if portrait:
            bw, bh = bh, bw
    else:
        bw, bh = max(16, s.custom_w), max(16, s.custom_h)
    scale = min(bw / in_w, bh / in_h)
    return safe_even(in_w * scale), safe_even(in_h * scale)


def compute_output_fps(in_fps: float, s: JobSettings) -> float:
    if s.fps_preset == "off":
        return in_fps
    if s.fps_preset == "2x":
        return in_fps * 2.0
    if s.fps_preset == "48":
        target = (48000.0 / 1001.0) if abs(in_fps - 23.976) < 0.1 else 48.0
        return in_fps if in_fps >= target - 0.5 else target
    if s.fps_preset == "60":
        target = (60000.0 / 1001.0) if (abs(in_fps - 23.976) < 0.1 or abs(in_fps - 29.97) < 0.1) else 60.0
        return in_fps if in_fps >= target - 0.5 else target
    return max(1.0, s.custom_fps)


def compute_upscale_factor(in_w: int, in_h: int, out_w: int, out_h: int) -> int:
    ratio = max(out_w / max(1, in_w), out_h / max(1, in_h))
    if ratio <= 1.02:
        return 1
    if ratio <= 2.02:
        return 2
    if ratio <= 3.02:
        return 3
    return 4


SIZE_LOW, SIZE_AIM, SIZE_HIGH = 0.80, 1.10, 1.40


def effective_target_mb(info: MediaInfo, s: JobSettings) -> float:
    if s.size_unit == "GB":
        return s.target_value * 1024.0
    if s.size_unit == "%":
        base_mb = (info.file_size_bytes / (1024.0 * 1024.0)) if info.file_size_bytes > 0 else 750.0
        return base_mb * (s.target_value / 100.0)
    return s.target_value


def build_encode_plan(info: MediaInfo, s: JobSettings, hw: SystemProfile) -> EncodePlan:
    out_w, out_h = compute_output_dims(info.width, info.height, s)
    out_fps = compute_output_fps(info.fps, s)
    route = choose_optimal_route(
        sp=hw,
        src_w=info.width,
        src_h=info.height,
        src_fps=info.fps,
        out_w=out_w,
        out_h=out_h,
        out_fps=out_fps,
        content_type=s.content_type,
        strategy=s.strategy,
        codec_override=s.codec,
        encoder_override=s.encoder_choice,
        use_10bit_req=s.use_10bit,
        pipeline_override=s.pipeline_mode,
        upscaler_override=s.upscaler,
        gpu_override=s.gpu_id,
        tile_override=s.tile_size,
        chunk_override=s.chunk_sec,
    )

    codec, enc = route.codec, route.encoder
    dur = max(1.0, info.duration if info.duration > 0 else 1440.0)
    pps = max(1.0, out_w * out_h * out_fps)
    _, bpp_opt, _ = BPP_TABLE[(s.content_type, codec)]
    opt_kbps = max(400, int(pps * bpp_opt / 1000.0))
    base_cq = calibrated_cq(s.content_type, codec, enc)

    if s.size_mode == "auto":
        rate_mode = "vmaf_search" if (s.vmaf_auto and hw.engines.ffmpeg_has_libvmaf) else "cq"
        low_mb = ((opt_kbps * 0.70 + info.audio_kbps) * dur) / (8.0 * 1048.576 * 0.97)
        high_mb = ((opt_kbps * 1.45 + info.audio_kbps) * dur) / (8.0 * 1048.576 * 0.97)
        return EncodePlan(rate_mode, codec, enc, route.use_10bit, route.use_uhq, base_cq, opt_kbps, (low_mb + high_mb) * 0.5, low_mb, high_mb, route)

    if s.size_mode == "cq":
        cq = s.manual_cq
        ratio = math.pow(1.13, base_cq - cq)
        est_v = max(250, int(opt_kbps * ratio))
        low_mb = ((est_v * 0.70 + info.audio_kbps) * dur) / (8.0 * 1048.576 * 0.97)
        high_mb = ((est_v * 1.40 + info.audio_kbps) * dur) / (8.0 * 1048.576 * 0.97)
        return EncodePlan("cq", codec, enc, route.use_10bit, route.use_uhq, cq, est_v, (low_mb + high_mb) * 0.5, low_mb, high_mb, route)

    t_mb = effective_target_mb(info, s)
    total_kbps = t_mb * SIZE_AIM * 1048576 * 8 / (1000 * (info.duration or dur))
    audio = info.audio_kbps
    if s.container == "mp4" and any(c not in MP4_SAFE_AUDIO for c in info.audio_codecs):
        audio = 192 * len(info.audio_codecs)
    vkbps = max(16, int(total_kbps * 0.985 - audio))
    # The CQ sampler uses fps duplication and cannot predict the residuals
    # of motion-compensated frames. Never use it to budget an interpolated job.
    rate_mode = "cq_search" if s.action_safe_cq and out_fps <= info.fps + 0.5 else "vbr_wide"
    return EncodePlan(rate_mode, codec, enc, route.use_10bit, route.use_uhq, base_cq, vkbps, t_mb, t_mb * SIZE_LOW, t_mb * SIZE_HIGH, route)


def build_ff_encoder_args(plan: EncodePlan, content_type: str, high_eff: bool, force_cq: Optional[int] = None) -> list[str]:
    enc = plan.encoder
    codec = plan.codec
    pix_10 = plan.use_10bit
    cq = force_cq if force_cq is not None else plan.cq_value
    is_vbr = plan.rate_mode == "vbr_wide" and force_cq is None
    vkbps = plan.video_kbps
    max_k = int(vkbps * 2.8)
    buf_k = int(vkbps * 4.0)
    fast_mode = plan.route.encoder_preset == "fast"

    args: list[str] = ["-c:v", enc]
    if enc.endswith("_nvenc"):
        preset = "p5" if fast_mode else ("p7" if high_eff else "p6")
        args += ["-preset", preset, "-pix_fmt", "p010le" if pix_10 else "yuv420p"]
        if codec == "hevc" and pix_10:
            args += ["-profile:v", "main10"]
        if high_eff and not fast_mode:
            if plan.use_uhq:
                args += ["-tune", "uhq", "-bf", "4", "-tf_level", "0" if content_type == "anime" else "4"]
            else:
                args += ["-tune", "hq"]
                if codec in {"hevc", "h264"}:
                    args += ["-bf", "4"]
            args += ["-spatial-aq", "1", "-temporal-aq", "1", "-rc-lookahead", "25"]
        if is_vbr:
            mp = "qres" if fast_mode else "fullres"
            args += ["-rc", "vbr", "-b:v", f"{vkbps}k", "-maxrate", f"{max_k}k", "-bufsize", f"{buf_k}k", "-multipass", mp]
        else:
            args += ["-rc", "vbr", "-cq", str(cq), "-b:v", "0"]
            if high_eff and not fast_mode:
                args += ["-multipass", "fullres"]
    elif enc.endswith("_qsv"):
        preset = "faster" if fast_mode else ("slow" if high_eff else "medium")
        args += ["-preset", preset, "-pix_fmt", "p010le" if pix_10 else "nv12"]
        if codec == "hevc" and pix_10:
            args += ["-profile:v", "main10"]
        if high_eff and not fast_mode:
            args += ["-extbrc", "1"]
        if is_vbr:
            args += ["-b:v", f"{vkbps}k", "-maxrate", f"{max_k}k", "-bufsize", f"{buf_k}k"]
        else:
            args += ["-global_quality", str(cq)]
    elif enc.endswith("_amf"):
        qual = "speed" if fast_mode else "quality"
        args += ["-quality", qual, "-pix_fmt", "p010le" if pix_10 else "yuv420p"]
        if codec == "hevc" and pix_10:
            args += ["-profile:v", "main10"]
        if high_eff and not fast_mode:
            args += ["-vbaq", "1"]
        if is_vbr:
            args += ["-rc", "vbr_peak", "-b:v", f"{vkbps}k", "-maxrate", f"{max_k}k", "-bufsize", f"{buf_k}k"]
        else:
            args += ["-rc", "cqp", "-qp_i", str(cq), "-qp_p", str(cq)]
    elif enc == "libsvtav1":
        preset = "6" if (fast_mode or not high_eff) else "5"
        args += ["-preset", preset, "-pix_fmt", "yuv420p10le" if pix_10 else "yuv420p"]
        if high_eff:
            fg = 4 if content_type == "anime" else 6
            args += ["-svtav1-params", f"tune=0:enable-variance-boost=1:tf-strength=1:film-grain={fg}:tile-columns=1"]
        if is_vbr:
            args += ["-b:v", f"{vkbps}k"]
        else:
            args += ["-crf", str(cq)]
    elif enc == "libx265":
        preset = "fast" if fast_mode else ("slow" if high_eff else "medium")
        args += ["-preset", preset, "-pix_fmt", "yuv420p10le" if pix_10 else "yuv420p"]
        if high_eff:
            args += ["-x265-params", "aq-mode=3" if content_type == "anime" else "aq-mode=2"]
        if is_vbr:
            args += ["-b:v", f"{vkbps}k", "-maxrate", f"{max_k}k", "-bufsize", f"{buf_k}k"]
        else:
            args += ["-crf", str(cq)]
    else:
        args += ["-preset", "fast" if fast_mode else "medium", "-pix_fmt", "yuv420p"]
        if is_vbr:
            args += ["-b:v", f"{vkbps}k", "-maxrate", f"{max_k}k", "-bufsize", f"{buf_k}k"]
        else:
            args += ["-crf", str(cq)]
    return args


def build_rigaya_encode_args(
    enc: str,
    plan: EncodePlan,
    s: JobSettings,
    high_eff: bool,
) -> list[str]:
    args: list[str] = ["--codec", plan.codec]
    fast_mode = plan.route.encoder_preset == "fast"
    if enc == "nvencc":
        args += ["--preset", "p5" if fast_mode else ("p7" if high_eff else "p6")]
        if plan.codec == "hevc" and plan.use_10bit:
            args += ["--profile", "main10", "--output-depth", "10"]
        elif plan.codec == "av1" and plan.use_10bit:
            args += ["--output-depth", "10"]
        elif plan.codec == "h264":
            args += ["--profile", "high"]
        if high_eff and not fast_mode:
            args += ["--aq", "--aq-temporal", "--lookahead", "25"]
            if plan.codec in {"hevc", "h264"}:
                args += ["--bframes", "4"]
        if plan.rate_mode == "vbr_wide":
            mp = "2pass-quarter" if fast_mode else "2pass-full"
            args += ["--vbr", str(plan.video_kbps), "--max-bitrate", str(int(plan.video_kbps * 2.8)), "--multipass", mp]
        else:
            args += ["--qvbr", str(plan.cq_value)]
    elif enc == "qsvenc":
        args += ["--quality", "balanced" if fast_mode else ("best" if high_eff else "higher")]
        if plan.use_10bit and plan.codec != "h264":
            args += ["--output-depth", "10"]
        if plan.rate_mode == "vbr_wide":
            args += ["--vbr", str(plan.video_kbps), "--max-bitrate", str(int(plan.video_kbps * 2.8))]
        else:
            args += ["--icq", str(plan.cq_value)]
    else:
        args += ["--preset", "fast" if fast_mode else ("slow" if high_eff else "balanced")]
        if plan.use_10bit and plan.codec != "h264":
            args += ["--output-depth", "10"]
        if plan.rate_mode == "vbr_wide":
            args += ["--vbr", str(plan.video_kbps), "--max-bitrate", str(int(plan.video_kbps * 2.8))]
        else:
            args += ["--cqp", str(plan.cq_value)]
    return args


# ---------------------------------------------------------------------------
# Autonomous Interpolated Binary Search Engine (Target Size & VMAF)
# ---------------------------------------------------------------------------
def _map_standalone_to_ff_encoder(enc: str, codec: str, working: list[str]) -> Optional[str]:
    """ffmpeg encoder for the SAME codec, or None.

    Falling back to another codec (e.g. calibrating HEVC CQ and applying
    it to an AV1 plan) produces a meaningless CQ, so it is not offered.
    """
    if enc not in {"nvencc", "qsvenc", "vceenc"}:
        return enc
    suffix = {"nvencc": "nvenc", "qsvenc": "qsv", "vceenc": "amf"}[enc]
    cand = f"{codec}_{suffix}"
    if cand in working:
        return cand
    lib = {"av1": "libsvtav1", "hevc": "libx265", "h264": "libx264"}.get(codec)
    if lib and lib in working:
        return lib
    return None


def vmaf_plateau(tried, target):
    """Only stop a quality search on two successive expensive, marginal improvements."""
    if len(tried)<3:return False
    tail=list(tried.items())[-3:]
    for (q0,(_,mb0,v0)),(q1,(_,mb1,v1)) in zip(tail,tail[1:]):
        if v0 is None or v1 is None or not (q1<q0 and mb1>1.45*mb0 and
                v1<target-1 and 0<=v1-v0<.5):
            return False
    return True


def run_autonomous_cq_search(
    info: MediaInfo,
    s: JobSettings,
    hw: SystemProfile,
    plan: EncodePlan,
    cancel_evt: Optional[threading.Event] = None,
    on_step: Optional[Callable[[str], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Optional[CalibrationResult]:
    ep = hw.engines
    if not ep.ffmpeg:
        return None

    mapped_enc = _map_standalone_to_ff_encoder(plan.encoder, plan.codec, hw.working_encoders)
    if not mapped_enc:
        if log_cb:
            log_cb(f"  [Calibration] No same-codec ({plan.codec}) ffmpeg encoder for {plan.encoder}; keeping CQ {plan.cq_value}")
        return None
    sample_plan = EncodePlan(**plan.__dict__)
    sample_plan.encoder = mapped_enc

    out_w, out_h = compute_output_dims(info.width, info.height, s)
    out_fps = compute_output_fps(info.fps, s)
    dur = max(1.0, info.duration)
    vf = build_full_vf(out_w, out_h, s, ep, out_fps=out_fps, src_fps=info.fps)

    is_cpu = sample_plan.encoder.startswith("lib")
    want_vmaf = (plan.rate_mode == "vmaf_search") and ep.ffmpeg_has_libvmaf
    if dur < 20.0:
        starts, seg_len = [max(0.0, dur * 0.15)], min(2.5, max(1.0, dur * 0.5))
    elif is_cpu or want_vmaf:
        starts, seg_len = [dur * 0.20, dur * 0.50, dur * 0.80], 2.0
    else:
        starts, seg_len = [dur * 0.15, dur * 0.40, dur * 0.65, dur * 0.85], 2.5

    tmp_dir = Path(tempfile.mkdtemp(prefix="celscale_cal_"))
    try:
        ref_clips: dict[int, Path] = {}
        if want_vmaf:
            for idx, st_sec in enumerate(starts):
                if cancel_evt and cancel_evt.is_set():
                    return None
                r_path = tmp_dir / f"ref_{idx}.mkv"
                rc, _ = run_cmd(
                    [
                        str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                        "-ss", f"{st_sec:.2f}", "-i", str(info.path), "-t", f"{seg_len:.2f}",
                        "-map", "0:V:0", "-an", "-sn", "-vf", vf,
                        "-c:v", "ffv1", "-level", "3", str(r_path),
                    ],
                    timeout=60,
                )
                if rc == 0 and r_path.is_file():
                    ref_clips[idx] = r_path
            if not ref_clips:
                want_vmaf = False

        def eval_cq(cq_val: int) -> Optional[tuple[float, float, Optional[float]]]:
            total_b = 0
            total_s = 0.0
            vmafs: list[float] = []
            for idx, st_sec in enumerate(starts):
                if cancel_evt and cancel_evt.is_set():
                    return None
                out_f = tmp_dir / f"c{cq_val}_{idx}.mkv"
                ok = False
                for high_eff in (True, False):
                    if want_vmaf and idx in ref_clips:
                        cmd = [
                            str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                            "-i", str(ref_clips[idx]),
                            *build_ff_encoder_args(sample_plan, s.content_type, high_eff, force_cq=cq_val),
                            str(out_f),
                        ]
                    else:
                        cmd = [
                            str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                            "-ss", f"{st_sec:.2f}", "-i", str(info.path), "-t", f"{seg_len:.2f}",
                            "-map", "0:V:0", "-an", "-sn", "-vf", vf,
                            *build_ff_encoder_args(sample_plan, s.content_type, high_eff, force_cq=cq_val),
                            str(out_f),
                        ]
                    rc, _ = run_cmd(cmd, timeout=90)
                    if rc == 0 and out_f.is_file() and out_f.stat().st_size > 1000:
                        ok = True
                        break
                if not ok:
                    continue
                total_b += out_f.stat().st_size
                total_s += seg_len
                if want_vmaf and idx in ref_clips:
                    rc_v, out_v = run_cmd(
                        [
                            str(ep.ffmpeg), "-hide_banner",
                            "-i", str(out_f), "-i", str(ref_clips[idx]),
                            "-lavfi", "[0:v]setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];[d][r]libvmaf"
                            + f"=n_threads={min(8,os.cpu_count() or 2)}:n_subsample={2 if out_fps >= info.fps*1.99 else 1}",
                            "-f", "null", "-",
                        ],
                        timeout=60,
                    )
                    m = re.search(r"VMAF score:\s*([0-9.]+)", out_v)
                    if rc_v == 0 and m:
                        vmafs.append(float(m.group(1)))
            if total_s <= 0.1 or total_b <= 0:
                return None
            vkbps = (total_b * 0.985 * 8.0) / (total_s * 1000.0)
            # Sample vf only duplicates frames to out_fps (cheap to encode);
            # real RIFE/FRUC frames are unique. Observed 2026-12-25:
            # projected 489MB -> actual 1.21GB (2.47x ~= fps ratio 2.5).
            if plan.route.interp_backend not in {"off", ""} and out_fps > info.fps + 0.5:
                vkbps *= math.sqrt(out_fps / max(0.5, info.fps))
            total_mb = ((vkbps + info.audio_kbps) * dur) / (8.0 * 1048.576 * 0.97)
            mean_vmaf = (sum(vmafs) / len(vmafs)) if vmafs else None
            return vkbps, total_mb, mean_vmaf

        if plan.rate_mode in {"cq", "vbr_wide"}:
            if on_step:
                on_step(f"CQ {plan.cq_value}")
            res = eval_cq(plan.cq_value)
            if not res:
                return None
            vkbps, mb, vm = res
            if log_cb:
                log_cb(f"  [Sample] CQ {plan.cq_value} -> ~{vkbps / 1000:.2f} Mbps, Est. {fmt_size_mb(mb)}")
            return CalibrationResult("", plan.cq_value, vkbps, mb, vm)

        lo_cq, hi_cq = cq_bounds(sample_plan.encoder, sample_plan.codec)
        cur_cq = max(lo_cq, min(hi_cq, plan.cq_value))
        tried: dict[int, tuple[float, float, Optional[float]]] = {}
        best_cq = cur_cq
        best_err = float("inf")

        max_iters = 4
        for step in range(max_iters):
            if cancel_evt and cancel_evt.is_set():
                return None
            if cur_cq in tried:
                break
            if on_step:
                on_step(f"step {step + 1}/{max_iters} · CQ {cur_cq}")
            res = eval_cq(cur_cq)
            if not res:
                break
            vkbps, mb, vm = res
            tried[cur_cq] = res

            if want_vmaf and vm is not None:
                err = abs(vm - s.vmaf_target)
                if log_cb:
                    log_cb(f"  [VMAF Search {step + 1}/{max_iters}] CQ {cur_cq} -> VMAF {vm:.2f} (target {s.vmaf_target:.1f}), Est. {fmt_size_mb(mb)}")
                if s.strategy=="auto" and vmaf_plateau(tried, s.vmaf_target):
                    if log_cb:
                        log_cb(f"  [VMAF] Diminishing returns. Keeping CQ {best_cq}, sample target not reached.")
                    break
                if vm >= s.vmaf_target - 0.35 and (err < best_err or cur_cq > best_cq):
                    best_cq, best_err = cur_cq, err
                elif best_err == float("inf") or err < best_err:
                    best_cq, best_err = cur_cq, err
                if abs(vm - s.vmaf_target) <= 0.45 or (s.strategy=="auto" and 0 <= vm-s.vmaf_target <= .65):
                    break
                if vm > s.vmaf_target:
                    lo_cq = cur_cq + 1
                else:
                    hi_cq = cur_cq - 1
                if lo_cq > hi_cq:
                    break
                delta = int(round((vm - s.vmaf_target) * 1.1))
                nxt = max(lo_cq, min(hi_cq, cur_cq + (delta if delta != 0 else (1 if vm > s.vmaf_target else -1))))
                cur_cq = nxt if nxt not in tried else (lo_cq + hi_cq) // 2
            else:
                target_mb = plan.target_mb * SIZE_AIM
                err = abs(mb - target_mb) / target_mb
                if log_cb:
                    log_cb(f"  [CQ Size Search {step + 1}/{max_iters}] CQ {cur_cq} -> Est. {fmt_size_mb(mb)} (target {fmt_size_mb(target_mb)})")
                if err < best_err:
                    best_cq, best_err = cur_cq, err
                if err <= 0.05:
                    break
                if mb > target_mb:
                    lo_cq = cur_cq + 1
                else:
                    hi_cq = cur_cq - 1
                if lo_cq > hi_cq:
                    break
                ratio = mb / max(1.0, target_mb)
                est_delta = int(round(math.log(max(0.1, ratio)) / math.log(1.12)))
                if est_delta == 0:
                    est_delta = 1 if mb > target_mb else -1
                nxt = max(lo_cq, min(hi_cq, cur_cq + est_delta))
                cur_cq = nxt if nxt not in tried else (lo_cq + hi_cq) // 2

        if best_cq not in tried:
            return None
        b_vkbps, b_mb, b_vm = tried[best_cq]
        return CalibrationResult("", best_cq, b_vkbps, b_mb, b_vm)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Background Threads: Calibration & Dynamic Batch Worker
# ---------------------------------------------------------------------------
class CalibrationThread(QThread):
    step_msg = Signal(str)
    log_msg = Signal(str)
    done_cal = Signal(str, object)
    failed = Signal(str)

    def __init__(self, info: MediaInfo, s: JobSettings, hw: SystemProfile, sig: str, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.info, self.s, self.hw, self.sig = info, s, hw, sig
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            plan = build_encode_plan(self.info, self.s, self.hw)
            res = run_autonomous_cq_search(
                self.info, self.s, self.hw, plan,
                cancel_evt=self._cancel,
                on_step=lambda st: self.step_msg.emit(st),
                log_cb=lambda ln: self.log_msg.emit(ln),
            )
            if not res:
                self.failed.emit("Calibration produced no result.")
                return
            res.settings_sig = self.sig
            self.done_cal.emit(str(self.info.path.resolve()), res)
        except Exception as exc:
            self.failed.emit(str(exc))


class ProcessingWorker(QThread):
    engine_changed = Signal(str, object)
    item_status = Signal(str, str, str)
    progress = Signal(int, str)
    log_msg = Signal(str)
    all_done = Signal(int, int)

    def __init__(
        self,
        items: list[tuple[str, MediaInfo]],
        settings: JobSettings,
        hw: SystemProfile,
        lang: str,
        cal_cache: dict[str, CalibrationResult],
        cal_sig: str,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._pending: list[tuple[str, MediaInfo]] = list(items)
        self._queue_lock = threading.Lock()
        self._current_uid: Optional[str] = None
        self._completed_count: int = 0
        self.settings = settings
        self.hw = hw
        self.lang = lang
        self.cal_cache = cal_cache
        self.cal_sig = cal_sig
        self._cancel = threading.Event()
        self._active_procs: list[subprocess.Popen] = []
        self._proc_lock = threading.Lock()
        self._active_engine = None

    def _report_engine(self, plan, interpolation, upscale, model="", encoder=None):
        engine = EnginePath(interpolation, model, upscale, encoder or plan.encoder, plan.codec, plan.use_10bit)
        self._active_engine = engine
        self.engine_changed.emit(self.current_running_uid() or "", engine)
        self.log_msg.emit(f"  [Pipeline] {engine.summary()}")

    def _tr(self, key: str) -> str:
        return I18N[self.lang].get(key, key)

    def set_keep_resume_override(self, keep: bool) -> None:
        self.settings.keep_resume = bool(keep)

    def current_running_uid(self) -> Optional[str]:
        with self._queue_lock:
            return self._current_uid

    def remove_pending_uids(self, uids: set[str]) -> set[str]:
        removed: set[str] = set()
        with self._queue_lock:
            new_pending: list[tuple[str, MediaInfo]] = []
            for uid, info in self._pending:
                if uid in uids and uid != self._current_uid:
                    removed.add(uid)
                else:
                    new_pending.append((uid, info))
            self._pending = new_pending
        return removed

    def reorder_pending(self, ordered_uids: list[str]) -> None:
        with self._queue_lock:
            rank = {u: idx for idx, u in enumerate(ordered_uids)}
            self._pending.sort(key=lambda pair: rank.get(pair[0], 10**9))

    def cancel(self) -> None:
        self._cancel.set()
        with self._proc_lock:
            for p in self._active_procs:
                try:
                    p.terminate()
                except OSError:
                    pass
            time.sleep(0.35)
            for p in self._active_procs:
                if p.poll() is None:
                    try:
                        p.kill()
                    except OSError:
                        pass

    def _reg(self, p: subprocess.Popen) -> None:
        with self._proc_lock:
            self._active_procs.append(p)

    def _unreg(self, p: subprocess.Popen) -> None:
        with self._proc_lock:
            if p in self._active_procs:
                self._active_procs.remove(p)

    @staticmethod
    def _drain_pipe_async(stream, sink: bytearray) -> threading.Thread:
        """Drain a PIPE stream into a capped tail buffer on a thread.

        Every stderr=PIPE must be drained concurrently: a chatty child
        fills the ~64KB pipe buffer and blocks forever while the parent
        waits on the downstream process (deadlock).
        """
        def _drain() -> None:
            try:
                while True:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    sink.extend(chunk)
                    if len(sink) > 16000:
                        del sink[:8000]
            except (OSError, ValueError):
                pass
        th = threading.Thread(target=_drain, daemon=True)
        th.start()
        return th

    def _run_monitored(
        self,
        cmd: list[str],
        cwd: Optional[Path] = None,
        out_dir: Optional[Path] = None,
        expected_files: int = 0,
        on_frac: Optional[Callable[[float], None]] = None,
        log_head_lines: bool = False,
    ) -> int:
        if self._cancel.is_set():
            return -1
        self.log_msg.emit(f"  [cmd] {' '.join(str(c) for c in cmd)[:400]}")
        _t_cmd = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW,
        )
        self._reg(proc)
        tail = bytearray()
        head_logged = False

        def drain() -> None:
            nonlocal head_logged
            assert proc.stdout is not None
            hb = bytearray()
            while True:
                ch = proc.stdout.read(4096)
                if not ch:
                    break
                if log_head_lines and not head_logged:
                    hb.extend(ch)
                    if len(hb) >= 240 or b"\n" in hb:
                        txt = hb.decode("utf-8", "replace")
                        m_gpu = re.search(r"\[\d+\s+([^\]]*?(?:GeForce|Radeon|Arc)[^\]]*)\]", txt)
                        if m_gpu:
                            self.log_msg.emit(f"  [Vulkan] {m_gpu.group(1).strip()}")
                        head_logged = True
                tail.extend(ch)
                if len(tail) > 16000:
                    del tail[:8000]

        t = threading.Thread(target=drain, daemon=True)
        t.start()
        while proc.poll() is None:
            if self._cancel.is_set():
                proc.terminate()
                break
            if out_dir and expected_files > 0 and on_frac:
                try:
                    on_frac(min(0.99, sum(1 for _ in out_dir.glob("*.png")) / expected_files))
                except OSError:
                    pass
            try:
                proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                pass
        rc = proc.wait()
        t.join(timeout=2)
        if not t.is_alive():
            proc.stdout.close()
        self._unreg(proc)
        if rc != 0 and not self._cancel.is_set():
            self.log_msg.emit(f"[CMD ERR {rc}] {' '.join(cmd[:4])} ...\n{tail.decode('utf-8', 'replace')[-900:]}")
        return rc

    def _run_rigaya_with_progress(
        self,
        cmd: list[str],
        idx: int,
        total: int,
        route_label: str,
        stdin_pipe=None,
        expected_frames: int = 0,
    ) -> int:
        if self._cancel.is_set():
            return -1
        proc = subprocess.Popen(
            cmd,
            stdin=stdin_pipe if stdin_pipe is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW,
        )
        self._reg(proc)
        tail = bytearray()
        t0 = time.monotonic()
        pct_re = re.compile(rb"\[(\d+(?:\.\d+)?)%\]")
        assert proc.stdout is not None
        while True:
            if self._cancel.is_set():
                proc.terminate()
                break
            chunk = proc.stdout.read(256)
            if not chunk:
                break
            tail.extend(chunk)
            if len(tail) > 16000:
                del tail[:8000]
            if expected_frames > 0:
                fm = re.findall(rb"(\d+) frames", chunk)
                if fm:
                    done_f = int(fm[-1])
                    pct = max(1, min(99, int(done_f * 100 / expected_frames)))
                    elapsed = time.monotonic() - t0
                    fps_now = done_f / elapsed if elapsed > 0 else 0
                    eta = (expected_frames - done_f) / fps_now if fps_now > 0 else 0
                    self.progress.emit(pct, f"{route_label} {done_f}/{expected_frames} frames ({pct}%) {fps_now:.1f} fps ETA {fmt_duration(eta)}")
            matches = pct_re.findall(chunk)
            if matches:
                try:
                    pct = max(5, min(94, int(float(matches[-1]))))
                    eta = ((time.monotonic() - t0) * (100.0 - pct) / pct) if pct > 5 else 0.0
                    self.progress.emit(
                        pct,
                        self._tr("msg_zero_disk_progress").format(idx=idx + 1, total=total, route=route_label, pct=pct, eta=fmt_duration(eta)),
                    )
                except ValueError:
                    pass
        rc = proc.wait()
        self._unreg(proc)
        if rc != 0 and not self._cancel.is_set():
            self.log_msg.emit(f"[GPU PASS ERR {rc}] {tail.decode('utf-8', 'replace')[-800:]}")
        return rc

    def _run_ffmpeg_progress(
        self,
        cmd: list[str],
        duration: float,
        idx: int,
        total: int,
        plan: EncodePlan,
        stdin_pipe=None,
        label_override: str = "",
        extra_env: Optional[dict[str, str]] = None,
    ) -> int:
        if self._cancel.is_set():
            return -1
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        proc = subprocess.Popen(
            cmd,
            stdin=stdin_pipe if stdin_pipe is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=CREATE_NO_WINDOW,
        )
        self._reg(proc)
        errs: list[str] = []

        def drain_err() -> None:
            assert proc.stderr is not None
            for ln in proc.stderr:
                errs.append(ln)
                if len(errs) > 60:
                    del errs[:20]

        t = threading.Thread(target=drain_err, daemon=True)
        t.start()
        t0 = time.monotonic()
        dur = max(1.0, duration)
        last_time,last_media=t0,0.0
        assert proc.stdout is not None
        for line in proc.stdout:
            if self._cancel.is_set():
                proc.terminate()
                break
            if line.startswith("out_time_us="):
                try:
                    sec = int(line.split("=", 1)[1].strip()) / 1_000_000.0
                    now=time.monotonic()
                    if now-last_time>=60:
                        self.log_msg.emit(f"  [Speed] {label_override or plan.encoder} "
                            f"elapsed={now-t0:.1f}s media={sec:.1f}s "
                            f"interval={(sec-last_media)/(now-last_time):.2f}x average={sec/(now-t0):.2f}x")
                        last_time,last_media=now,sec
                    pct = max(5, min(99, int((sec / dur) * 100.0)))
                    eta = ((time.monotonic() - t0) * (100.0 - pct) / pct) if pct > 5 else 0.0
                    if label_override:
                        txt = self._tr("msg_vspipe_progress").format(idx=idx + 1, total=total, backend=label_override, pct=pct, eta=fmt_duration(eta))
                    elif plan.rate_mode == "vbr_wide":
                        txt = self._tr("msg_direct_vbr").format(idx=idx + 1, total=total, pct=pct, eta=fmt_duration(eta))
                    else:
                        txt = self._tr("msg_direct_progress").format(idx=idx + 1, total=total, cq=plan.cq_value, pct=pct, eta=fmt_duration(eta))
                    self.progress.emit(pct, txt)
                except ValueError:
                    pass
        rc = proc.wait()
        t.join(timeout=2)
        proc.stdout.close()
        if not t.is_alive() and proc.stderr:
            proc.stderr.close()
        self._unreg(proc)
        if rc != 0 and not self._cancel.is_set():
            self.log_msg.emit(f"[FFMPEG ERR {rc}]\n" + "".join(errs)[-900:])
        return rc

    def _rigaya_exe(self, enc: str) -> Optional[Path]:
        ep = self.hw.engines
        if enc == "nvencc":
            return ep.nvencc
        if enc == "qsvenc":
            return ep.qsvenc
        if enc == "vceenc":
            return ep.vceenc
        return None

    def _remux_with_original(self, video_only: Path, src: Path, out_path: Path, info: MediaInfo, crop_right: int = 0, crop_bottom: int = 0, codec: str = "") -> bool:
        ep = self.hw.engines
        assert ep.ffmpeg is not None
        s = self.settings
        self.progress.emit(96, self._tr("msg_muxing"))
        mux_cmd = [
            str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_only), "-i", str(src),
            "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy",
        ]
        if video_only.suffix in (".hevc",".h264"):
            mux_cmd[5:5] = ["-fflags","+genpts","-r",f"{compute_output_fps(info.fps,s):.8f}"]
        if crop_right or crop_bottom:
            # RIFE-OV needed multiple-of-32 frames; hide the padded strip.
            # HEVC/H264: SPS crop via bitstream filter (decoder-applied).
            # AV1/other: container crop metadata (player-dependent; worst
            # case a few black pixels at the edge).
            if codec in {"hevc", "h264"}:
                mux_cmd += ["-bsf:v", f"{codec}_metadata=crop_right={crop_right}:crop_bottom={crop_bottom}"]
            mux_cmd += ["-metadata:s:v:0", f"crop_right={crop_right}", "-metadata:s:v:0", f"crop_bottom={crop_bottom}"]
        if s.container == "mkv":
            mux_cmd += ["-map", "1:s?", "-map", "1:t?", "-map_chapters", "1", "-c:a", "copy", "-c:s", "copy"]
        else:
            all_safe = all(ac in MP4_SAFE_AUDIO for ac in info.audio_codecs) if info.audio_codecs else True
            mux_cmd += ["-c:a", "copy" if all_safe else "aac"]
            if not all_safe:
                mux_cmd += ["-b:a", "192k"]
            mux_cmd += ["-movflags", "+faststart"]
        mux_cmd += [str(out_path)]
        return self._run_monitored(mux_cmd) == 0 and out_path.is_file()

    # -- Bluesky FRC (DirectShow) encode bridge -------------------------------
    # Failure chain fixed in v1.3.0 (RX 570 screenshot: ffmpeg could not open
    # the .avs at all, then silently fell back to the Vulkan chunk path):
    #  1. FFmpeg >= 2026-11 no longer selects the AviSynth demuxer by the
    #     .avs extension (security change); "-f avisynth" is now required.
    #  2. ffmpeg loads AviSynth.dll from its own folder / System32, not from
    #     PATH, so the portable x64 DLL is copied next to ffmpeg.exe.
    #  3. DirectShowSource is an AviSynth+ plugin, not a built-in; portable
    #     installs have no registry autoload dir, so LoadPlugin it explicitly.
    #  4. The .avs lived under a Korean/parenthesised work path and was
    #     written as BOM-less UTF-8, so a non-ASCII source path could be
    #     mangled. Scripts now go to an ASCII temp dir as UTF-8 with BOM.
    #  5. Nothing verified BFRC was actually in the DirectShow graph;
    #     convertfps=true would happily duplicate 24p frames to 60p and call
    #     it interpolation. A short probe now measures the graph's real
    #     output fps first and the route aborts with a diagnosis instead.
    def _bfrc_script(self, src: Path, out_fps: Optional[float], legacy=False) -> str:
        ep = self.hw.engines
        def esc(path: Path) -> str:
            return str(path.resolve()).replace('"', '""')
        lines = []
        if ep.avisynth_dss_dll is not None:
            lines.append(f'LoadPlugin("{esc(ep.avisynth_dss_dll)}")')
        if out_fps is None:
            # Probe: no fps forcing, so the clip fps is whatever the
            # DirectShow graph (decoder -> BFRC?) actually outputs.
            lines.append(f'DirectShowSource("{esc(src)}", audio=false, timeout=30000, utf8=true)')
        else:
            lines.append(
                f'DirectShowSource("{esc(src)}", '
                f'audio=false, timeout=30000, utf8=true)'
            )
            lines.append("ConvertToYV12()")
        if legacy:
            lines = [line.removesuffix(", utf8=true)") + ")" if line.endswith(", utf8=true)") else line for line in lines]
        return "\n".join(lines) + "\n"

    def _bfrc_prepare(self) -> tuple[Optional[Path], str]:
        """Copy AviSynth.dll next to ffmpeg.exe; return (ascii_temp_dir, err)."""
        ep = self.hw.engines
        # The NV12 stream path needs only ffmpeg + the BFRC filter.
        # AviSynth is required solely by the legacy .grf fallback, so its
        # absence must not block the proven path.
        if not (ep.ffmpeg and ep.bfrc_dll):
            return None, "missing BFRC components (run Install Engines)"
        if ep.avisynth_dll and ep.ffmpeg_has_avisynth:
            try:
                dst = ep.ffmpeg.parent / "AviSynth.dll"
                if not dst.is_file() or dst.stat().st_size != ep.avisynth_dll.stat().st_size:
                    shutil.copy2(ep.avisynth_dll, dst)
            except OSError:
                pass  # legacy fallback only; NV12 path unaffected
        tmp = Path(tempfile.gettempdir()) / "CelScale_bfrc"
        try:
            tmp.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return None, f"cannot create BFRC temp dir ({exc})"
        return tmp, ""

    def _bfrc_probe_fps(self, info: MediaInfo, tmp: Path, legacy=False) -> tuple[float, str]:
        """Measure the DirectShow graph output fps; (0.0, diagnosis) on failure."""
        ep = self.hw.engines
        assert ep.ffmpeg is not None
        avs = tmp / "probe.avs"
        avs.write_text(self._bfrc_script(info.path, None, legacy), encoding="mbcs" if legacy else "utf-8")
        env = os.environ.copy()
        if ep.avisynth_dll is not None:
            env["PATH"] = str(ep.avisynth_dll.parent) + os.pathsep + env.get("PATH", "")
        try:
            proc = subprocess.Popen(
                [str(ep.ffmpeg), "-hide_banner", "-f", "avisynth", "-i", str(avs),
                 "-frames:v", "3", "-f", "null", "-"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                env=env, creationflags=CREATE_NO_WINDOW,
            )
            self._reg(proc)
            try:
                stdout_s, stderr_s = proc.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout_s, stderr_s = proc.communicate()
                raise
            finally:
                self._unreg(proc)
            out = (stderr_s or "") + (stdout_s or "")
        except Exception as exc:
            return 0.0, f"probe could not run ({exc})"
        finally:
            avs.unlink(missing_ok=True)
        m = re.search(r"Video:.*?([0-9]+(?:\.[0-9]+)?)\s*fps", out, re.DOTALL)
        if proc.returncode == 0 and m:
            return float(m.group(1)), ""
        _lines=[ln.strip() for ln in out.splitlines() if ln.strip()]
        _avs=[ln for ln in _lines if any(k in ln.lower() for k in ("avisynth","directshow","loadplugin"))]
        tail = " | ".join((_avs or _lines[-8:])[:6])[:600]
        return 0.0, tail or f"ffmpeg exit {proc.returncode}"

    def _run_bfrc_dshow_pass(
        self,
        idx: int,
        total: int,
        info: MediaInfo,
        out_w: int,
        out_h: int,
        out_fps: float,
        plan: EncodePlan,
        out_path: Path,
    ) -> bool:
        tmp, err = self._bfrc_prepare()
        if tmp is None:
            self.log_msg.emit(f"  [BFRC] Not started: {err}")
            return False

        # Keep the probe and encode on exactly the same source. A shared
        # size-keyed copy could silently substitute a previous same-size movie.
        with tempfile.TemporaryDirectory(dir=tmp, prefix="job-", ignore_cleanup_errors=True) as folder:
            work = Path(folder)
            src = info.path.resolve()
            if not str(src).isascii():
                alias = work / ("input" + src.suffix)
                try:
                    os.link(src, alias)
                    src = alias
                except OSError:
                    # Different volumes and network shares need native UTF-8.
                    pass
            return self._encode_bfrc_source(idx, total, info, out_w, out_h, out_fps,
                                            plan, out_path, work, src)

    def _bfrc_nv12_probe(self, info, out_fps, tmp, src):
        """Capped NV12 capture proving BFRC rate + frame generation.

        Returns measured fps, or 0.0 with the reason logged. This is the
        path proven on the RX 570 (diagnostic 1.7 T45); the .grf/AviSynth
        path below it produced static frames on the same machine.
        """
        ep = self.hw.engines
        if info.width % 2 or info.height % 2:
            self.log_msg.emit("[BFRC] NV12 probe skipped: odd source dimensions")
            return 0.0, info.width, info.height
        from celscale_bfrc import explicit_graph, motion_check
        from celscale_nv12 import validated_rate
        folder = tmp / "probe-nv12"
        folder.mkdir(exist_ok=True)
        log = lambda text: self.log_msg.emit("[BFRC] " + text)
        # Cap by bytes, not frames: 120 frames is 370MB at 1080p and
        # 1.5GB at 4K.
        frame_bytes = info.width * info.height * 3 // 2
        max_frames = max(24, min(120, 256 * 1024 * 1024 // max(1, frame_bytes)))
        capture = explicit_graph(src, folder, log, "nv12", timeout=90, max_frames=max_frames)
        if not capture:
            self.log_msg.emit("[BFRC] NV12 probe capture failed")
            return 0.0, info.width, info.height
        width, height = info.width, info.height
        graph_json = folder / "graph.json"
        if graph_json.is_file():
            try:
                negotiated = json.loads(graph_json.read_text(encoding="utf-8"))
                width = int(negotiated.get("width") or width)
                height = int(negotiated.get("height") or height)
            except (OSError, ValueError):
                pass
        if (width, height) != (info.width, info.height):
            self.log_msg.emit(f"[BFRC] Negotiated NV12 {width}x{height} (source {info.width}x{info.height})")
        try:
            samples = json.loads(capture.with_suffix(".json").read_text(encoding="utf-8"))
            fps = validated_rate(samples, width * height * 3 // 2,
                                 capture.stat().st_size)
        except (OSError, ValueError) as exc:
            self.log_msg.emit(f"[BFRC] NV12 probe invalid: {exc}")
            return 0.0, info.width, info.height
        if fps < info.fps + 1.0 or fps < out_fps * 0.97:
            self.log_msg.emit(
                f"[BFRC] NV12 probe {fps:.3f} fps cannot supply {out_fps:.3f} fps. "
                "Check BlueskyFRCUtil: Device = RX 570, Enable AMD Fluid Motion ON, "
                f"output rate {out_fps:.0f}p/x2, decode function with LAV external decoder.")
            return 0.0, info.width, info.height
        try:
            probe = subprocess.run(
                [str(ep.ffmpeg), "-nostdin", "-v", "error", "-f", "rawvideo",
                 "-pixel_format", "nv12", "-video_size", f"{width}x{height}",
                 "-framerate", str(fps), "-i", str(capture), "-an",
                 "-vf", "scale=96:54:flags=area,format=gray", "-f", "rawvideo", "-"],
                capture_output=True, timeout=45, creationflags=CREATE_NO_WINDOW)
            moving = motion_check(probe.stdout, info.fps, fps, log)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.log_msg.emit(f"[BFRC] NV12 motion probe failed: {exc}")
            return 0.0, info.width, info.height
        if probe.returncode or moving is False:
            self.log_msg.emit("[BFRC] NV12 frames are duplicated/static; frame generation unverified")
            return 0.0, info.width, info.height
        if moving is None:
            self.log_msg.emit("[BFRC] Static opening; NV12 cadence verified, content check inconclusive")
        self.log_msg.emit(f"[BFRC] NV12 probe OK: {fps:.3f} fps (source {info.fps:.3f})")
        return fps, width, height

    def _run_bfrc_nv12_stream(self, idx, total, info, out_w, out_h, out_fps, plan, out_path, tmp, src):
        """BFRC interpolation -> upscale/filter -> encode, streaming NV12.

        Returns True on success, False to let the caller try the legacy
        .grf/AviSynth path. Target-size fitting is the caller's loop: this
        pass encodes exactly at plan's bitrate/CQ, and _fit_output retries
        with a corrected plan when the size misses.
        """
        ep, s = self.hw.engines, self.settings
        if "10" in (info.pix_fmt or ""):
            # BFRC negotiates 8-bit NV12 only; a 10-bit/HDR source is
            # downconverted by the decoder before interpolation. Say so
            # in the log instead of silently losing gradation.
            self.log_msg.emit(f"  [BFRC] source is {info.pix_fmt} (10-bit); BFRC path "
                      "downconverts to 8-bit NV12 before encoding")
        probe_fps, stream_w, stream_h = self._bfrc_nv12_probe(info, out_fps, tmp, src)
        if not probe_fps or self._cancel.is_set():
            return False
        from celscale_bfrc import stream_process
        vf = build_full_vf(out_w, out_h, s, ep, include_look=True)
        raw_in = ["-f", "rawvideo", "-pixel_format", "nv12",
                  "-video_size", f"{stream_w}x{stream_h}",
                  "-framerate", f"{probe_fps:.6f}", "-i", "-"]
        # Verified VCE device on the actual output format, when the plan
        # allows it; otherwise ffmpeg encodes (AMF/libx264/libx265...).
        vce_exe = self._rigaya_exe("vceenc")
        verified = self._polaris_rife_encoder(plan, out_w, out_h, probe_fps, tmp) \
            if plan.encoder in {"hevc_amf", "h264_amf", "vceenc", "libx264", "libx265"} else plan
        stream_seq = [0]
        def fresh_stream_dir():
            stream_seq[0] += 1
            d = tmp / f"stream-{stream_seq[0]}"
            d.mkdir(exist_ok=True)
            (d/"expected.json").write_text(json.dumps([stream_w,stream_h]),encoding="utf8")
            return d
        stream_dir = fresh_stream_dir()
        child = ff = vce = None
        try:
            child = stream_process(src, stream_dir)
            self._reg(child)
            if verified.vce_device is not None and vce_exe:
                device = verified.vce_device
                tmp_vid = tmp / f"bfrc_nv12_vce_{os.getpid()}.mkv"
                # Low-end AMD: Anime4K shader beats Lanczos for anime
                # and runs on the GPU; use it in the VCE stage.
                use_a4k = (s.content_type == "anime" and ep.vceenc_has_anime4k
                           and (out_w, out_h) != (stream_w, stream_h)
                           and s.upscaler in ("auto", "anime4k"))
                # Live action on low-end AMD: Lanczos resize in VCE +
                # FidelityFX CAS sharpening (shader, runs on RX 570).
                use_cas = (not use_a4k and s.content_type == "live"
                           and ep.vceenc_has_cas
                           and (out_w, out_h) != (stream_w, stream_h)
                           and s.upscaler == "auto")
                self._report_engine(verified, "bfrc_afm",
                                    "anime4k" if use_a4k else "lanczos+cas" if use_cas else "lanczos", encoder="vceenc")
                ff_vf = build_full_vf(stream_w, stream_h, s, ep, include_look=True) if (use_a4k or use_cas) else vf
                ff_cmd = [str(ep.ffmpeg), "-hide_banner", "-loglevel", "error",
                          *raw_in, "-an", "-vf", ff_vf, "-pix_fmt", "yuv420p",
                          "-f", "yuv4mpegpipe", "-"]
                vce_cmd = [str(vce_exe), "--y4m", "-i", "-", "--device", str(device),
                           *(["--vpp-anime4k-shader", "--output-res", f"{out_w}x{out_h}"] if use_a4k else
                             ["--output-res", f"{out_w}x{out_h}", "--vpp-resize", "algo=lanczos3",
                              "--vpp-cas", "sharpness=0.60"] if use_cas else []),
                           *build_rigaya_encode_args("vceenc", verified, s, False),
                           "-o", str(tmp_vid)]
                self.log_msg.emit(
                    f"  [BFRC] NV12 stream -> {out_w}x{out_h} -> VCEEncC device {device}")
                ff = subprocess.Popen(ff_cmd, stdin=child.stdout, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
                self._reg(ff)
                vce = subprocess.Popen(vce_cmd, stdin=ff.stdout, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
                self._reg(vce)
                if child.stdout:
                    child.stdout.close()
                if ff.stdout:
                    ff.stdout.close()
                ff_err_b, vce_err_b = bytearray(), bytearray()
                drains = [self._drain_pipe_async(p.stderr, b) if p.stderr else None
                          for p, b in ((ff, ff_err_b), (vce, vce_err_b))]
                t0 = time.monotonic()
                while vce.poll() is None:
                    if self._cancel.is_set():
                        for proc in (child, ff, vce):
                            if proc.poll() is None:
                                proc.terminate()
                        break
                    if tmp_vid.is_file() and info.duration > 0:
                        # Rough progress from output size vs target/estimate.
                        target = max(1.0, plan.target_mb * 1048576) if plan.target_mb else 0
                        if target:
                            pct = max(5, min(95, int(tmp_vid.stat().st_size / target * 100)))
                            self.progress.emit(pct, f"BFRC -> VCEEncC {pct}% "
                                               f"({fmt_duration(time.monotonic() - t0)} elapsed)")
                    time.sleep(0.5)
                vce.wait(timeout=60)
                ff.wait(timeout=60)
                child.wait(timeout=60)
                for proc in (child, ff, vce):
                    self._unreg(proc)
                for drain in drains:
                    if drain:
                        drain.join(timeout=2)
                ok = (not self._cancel.is_set() and child.returncode == 0
                      and ff.returncode == 0 and vce.returncode == 0
                      and tmp_vid.is_file() and tmp_vid.stat().st_size > 1024)
                if ok and self._remux_with_original(tmp_vid, info.path, out_path, info):
                    tmp_vid.unlink(missing_ok=True)
                    return True
                tail = (bytes(vce_err_b) or bytes(ff_err_b)).decode("utf-8", "replace").strip().splitlines()
                self.log_msg.emit(
                    f"  [BFRC] NV12->VCE pipe failed (child={child.returncode}, "
                    f"ffmpeg={ff.returncode}, vce={vce.returncode}): "
                    f"{tail[-1][:160] if tail else ''}")
                tmp_vid.unlink(missing_ok=True)
                out_path.unlink(missing_ok=True)
                return False
            if plan.encoder == "vceenc":
                self.log_msg.emit("[BFRC] No verified VCE device for NV12 stream")
                return False
            for high_eff in (True, False):
                if child.poll() is not None:
                    stream_dir = fresh_stream_dir()
                    child = stream_process(src, stream_dir)
                    self._reg(child)
                cmd = [str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                       "-progress", "pipe:1", "-nostats", *raw_in,
                       "-i", str(info.path), "-map", "0:v:0", "-map", "1:a?"]
                if s.container == "mkv":
                    cmd += ["-map", "1:s?", "-map", "1:t?", "-map_chapters", "1",
                            "-c:a", "copy", "-c:s", "copy"]
                else:
                    all_safe = all(ac in MP4_SAFE_AUDIO for ac in info.audio_codecs) if info.audio_codecs else True
                    cmd += ["-c:a", "copy" if all_safe else "aac"]
                    if not all_safe:
                        cmd += ["-b:a", "192k"]
                cmd += ["-vf", vf, *build_ff_encoder_args(plan, s.content_type, high_eff)]
                if s.container == "mp4":
                    cmd += ["-movflags", "+faststart"]
                cmd += [str(out_path)]
                self._report_engine(plan, "bfrc_afm", "lanczos")
                rc = self._run_ffmpeg_progress(
                    cmd, info.duration, idx, total, plan,
                    stdin_pipe=child.stdout, label_override="BFRC NV12 stream")
                if child.stdout:
                    child.stdout.close()
                if rc and child.poll() is None:
                    child.terminate()
                child.wait(timeout=60)
                self._unreg(child)
                if self._cancel.is_set():
                    out_path.unlink(missing_ok=True)
                    return False
                if rc == 0 and child.returncode == 0 and out_path.is_file() \
                        and out_path.stat().st_size > 1024:
                    return True
                self.log_msg.emit(
                    f"[BFRC] NV12 stream encode failed (ffmpeg={rc}, child={child.returncode})")
                out_path.unlink(missing_ok=True)
            return False
        except Exception as exc:
            self.log_msg.emit(f"[BFRC] NV12 stream failed: {exc}")
            out_path.unlink(missing_ok=True)
            return False
        finally:
            for proc in (vce,ff,child):
                if proc is None:
                    continue
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=5)
                    for pipe in (proc.stdout,proc.stderr):
                        if pipe and not pipe.closed:
                            pipe.close()
                except (OSError,subprocess.TimeoutExpired) as exc:
                    self.log_msg.emit(f"[BFRC] Process cleanup: {exc}")
                finally:
                    self._unreg(proc)
            report = stream_dir / "graph.log"
            if report.is_file():
                self.log_msg.emit("[BFRC] " + report.read_text(
                    encoding="utf-8", errors="replace").strip()[-600:])


    def _encode_bfrc_source(self, idx, total, info, out_w, out_h, out_fps, plan, out_path, tmp, src):
        ep, s = self.hw.engines, self.settings
        # Proven path first: direct NV12 capture/stream (diagnostic 1.7
        # T45). The .grf/AviSynth path below stays as fallback only.
        if self._run_bfrc_nv12_stream(idx, total, info, out_w, out_h, out_fps,
                                      plan, out_path, tmp, src):
            return True
        if self._cancel.is_set():
            return False
        self.log_msg.emit("[BFRC] NV12 stream unavailable. Trying legacy graph/AviSynth path.")
        if not (ep.avisynth_dll and ep.ffmpeg_has_avisynth):
            return False
        from celscale_bfrc import explicit_graph
        original_src=src
        graph = explicit_graph(src,tmp,lambda text:self.log_msg.emit("[BFRC] "+text))
        if graph:
            src = graph
        else:
            self.log_msg.emit("[BFRC] Explicit graph unavailable. Checking DirectShow automatic selection.")
        probe_fps, diag = self._bfrc_probe_fps(replace(info, path=src), tmp)
        legacy = False
        if probe_fps <= 0 and not self._cancel.is_set():
            # DirectShowSource before AviSynth+ 3.7.4 rejects utf8=true.
            # Never let the Windows ANSI conversion silently change the path.
            script = self._bfrc_script(src,None,True)
            if script.encode("mbcs","replace").decode("mbcs")==script:
                self.log_msg.emit(f"[BFRC] UTF-8 probe failed ({diag}). Trying legacy DirectShowSource.")
                legacy = True
                probe_fps, diag = self._bfrc_probe_fps(replace(info,path=src),tmp,True)
        if graph and probe_fps <= 0 and not self._cancel.is_set():
            self.log_msg.emit(f"[BFRC] Saved graph failed to reopen ({diag}). Checking automatic selection.")
            src,graph,legacy=original_src,None,False
            probe_fps,diag=self._bfrc_probe_fps(replace(info,path=src),tmp)
        if probe_fps <= 0:
            self.log_msg.emit(
                "  [BFRC] DirectShow graph did not open. Diagnosis: " + diag + "\n"
                "  [BFRC] Check: BlueskyFRCUtil once (Device = RX 570, Enable AMD Fluid Motion ON,\n"
                "         input/output rates set), LAV Filters registered, .NET 4.8.1 + VC++ runtimes."
            )
            return False
        if probe_fps < info.fps + 1.0 or abs(probe_fps - out_fps) > 0.6:
            self.log_msg.emit(
                f"  [BFRC] Graph {probe_fps:.3f} fps cannot supply {out_fps:.3f} fps without duplication.\n"
                "  [BFRC] Open BlueskyFRCUtil: Device = RX 570, Enable AMD Fluid Motion ON, "
                f"output rate {out_fps:.0f}p/x2, and enable the decode function (external decoder = LAV) "
                "so DirectShowSource graphs load BFRC. Status must show VpMode=FrameInterpolation."
            )
            return False
        self.log_msg.emit(f"  [BFRC] Probe OK: graph outputs {probe_fps:.3f} fps (source {info.fps:.3f}) — rate verified, frame content checked separately when sampled.")

        avs_path = tmp / f"celscale_bfrc_{os.getpid()}_{int(time.time())}.avs"
        avs_path.write_text(self._bfrc_script(src, out_fps, legacy), encoding="mbcs" if legacy else "utf-8")
        extra_env = {}
        if ep.avisynth_dll is not None:
            extra_env = {"PATH": str(ep.avisynth_dll.parent.resolve()) + os.pathsep + os.environ.get("PATH", "")}
        from celscale_bfrc import motion_check
        try:
            probe = subprocess.run([str(ep.ffmpeg),"-nostdin","-v","error","-f","avisynth",
                "-i",str(avs_path),"-an","-frames:v","48","-vf","scale=96:54:flags=area,format=gray",
                "-f","rawvideo","-"],capture_output=True,timeout=45,
                env={**os.environ,**extra_env},creationflags=CREATE_NO_WINDOW)
            moving = motion_check(probe.stdout,info.fps,probe_fps,
                                  lambda text:self.log_msg.emit("[BFRC] "+text))
            if probe.returncode or moving is False or (moving is None and not graph):
                self.log_msg.emit("[BFRC] Frame generation unverified, trying fallback. "+
                                  probe.stderr.decode("utf8","replace")[-250:])
                return False
            if moving is None:
                self.log_msg.emit("[BFRC] Static opening. Only explicit graph and cadence verified.")
        except (OSError,subprocess.TimeoutExpired) as e:
            self.log_msg.emit(f"[BFRC] Motion probe failed: {e}")
            return False
        vf = build_full_vf(out_w, out_h, s, ep)
        # Use VCE device ordinals verified on the actual output format.
        vce_exe = self._rigaya_exe("vceenc")
        verified = self._polaris_rife_encoder(plan, out_w, out_h, probe_fps, tmp,
            avs=avs_path, filters=vf) if plan.encoder in {"hevc_amf","h264_amf","vceenc","libx264","libx265"} else plan
        if verified.vce_device is not None and vce_exe:
            device = verified.vce_device
            tmp_vid = tmp / f"bfrc_vce_{os.getpid()}.mkv"
            self._report_engine(verified, "bfrc_afm", plan.route.upscale_backend, encoder="vceenc")
            ff_cmd = [str(ep.ffmpeg), "-hide_banner", "-loglevel", "error",
                      "-f", "avisynth", "-i", str(avs_path), "-an",
                      "-vf", vf, "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", "-"]
            vce_cmd = [str(vce_exe), "--y4m", "-i", "-", "--device", str(device),
                       *build_rigaya_encode_args("vceenc", verified, s, False),
                       "-o", str(tmp_vid)]
            self.log_msg.emit(f"  [BFRC] Fluid Motion on legacy AMD -> VCEEncC verified device {device}")
            try:
                env = dict(os.environ)
                env.update(extra_env)
                ff = subprocess.Popen(ff_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      creationflags=CREATE_NO_WINDOW, env=env)
                self._reg(ff)
                vce = subprocess.Popen(vce_cmd, stdin=ff.stdout, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
                self._reg(vce)
                if ff.stdout:
                    ff.stdout.close()
                ff_err_b, vce_err_b = bytearray(), bytearray()
                ff_drain = self._drain_pipe_async(ff.stderr, ff_err_b) if ff.stderr else None
                vce_drain = self._drain_pipe_async(vce.stderr, vce_err_b) if vce.stderr else None
                try:
                    vce.wait(timeout=7200)
                    ff.wait(timeout=60)
                finally:
                    self._unreg(ff)
                    self._unreg(vce)
                if ff_drain:
                    ff_drain.join(timeout=2)
                if vce_drain:
                    vce_drain.join(timeout=2)
                vce_err, ff_err = bytes(vce_err_b), bytes(ff_err_b)
                if not self._cancel.is_set() and vce.returncode == 0 and ff.returncode == 0 \
                        and tmp_vid.is_file() and tmp_vid.stat().st_size > 1024:
                    if self._remux_with_original(tmp_vid, info.path, out_path, info):
                        tmp_vid.unlink(missing_ok=True)
                        avs_path.unlink(missing_ok=True)
                        return True
                tail = (vce_err or ff_err or b"").decode("utf-8", "replace").strip().splitlines()
                self.log_msg.emit(f"  [BFRC] iGPU encode pipe failed (vce rc={vce.returncode}, ffmpeg rc={ff.returncode}): {tail[-1][:160] if tail else ''} — falling back to ffmpeg encode")
                tmp_vid.unlink(missing_ok=True)
            except Exception as exc:
                for _proc in (locals().get("ff"), locals().get("vce")):
                    if _proc is not None and _proc.poll() is None:
                        try:
                            _proc.terminate()
                        except OSError:
                            pass
                        self._unreg(_proc)
                self.log_msg.emit(f"  [BFRC] iGPU encode pipe failed ({exc}) — falling back to ffmpeg encode")
                tmp_vid.unlink(missing_ok=True)
        if plan.encoder == "vceenc":return False
        try:
            for high_eff in (True, False):
                vf = build_full_vf(out_w, out_h, s, ep, include_look=True)
                cmd = [
                    str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                    "-progress", "pipe:1", "-nostats",
                    "-f", "avisynth", "-i", str(avs_path),
                    "-i", str(info.path),
                    "-map", "0:v:0", "-map", "1:a?",
                ]
                if s.container == "mkv":
                    cmd += ["-map", "1:s?", "-map", "1:t?", "-map_chapters", "1", "-c:a", "copy", "-c:s", "copy"]
                else:
                    all_safe = all(ac in MP4_SAFE_AUDIO for ac in info.audio_codecs) if info.audio_codecs else True
                    cmd += ["-c:a", "copy" if all_safe else "aac"]
                    if not all_safe:
                        cmd += ["-b:a", "192k"]
                cmd += ["-vf", vf, *build_ff_encoder_args(plan, s.content_type, high_eff)]
                if s.container == "mp4":
                    cmd += ["-movflags", "+faststart"]
                cmd += [str(out_path)]

                self._report_engine(plan, "bfrc_afm", plan.route.upscale_backend)
                lbl = f"BFRC -> {plan.encoder}" if plan.route.is_heterogeneous else "BFRC Fluid Motion"
                rc = self._run_ffmpeg_progress(
                    cmd, info.duration, idx, total, plan,
                    label_override=lbl,
                    extra_env=extra_env,
                )
                if self._cancel.is_set():
                    out_path.unlink(missing_ok=True)
                    return False
                if rc == 0 and out_path.is_file() and out_path.stat().st_size > 1024:
                    return True
                out_path.unlink(missing_ok=True)
            return False
        finally:
            avs_path.unlink(missing_ok=True)


    def _log_temporal_counts(self, data):
        matches = re.findall(rb"CS_GRID (\d+) (\d+) (\d+) (\d+)", data)
        if matches:
            seen, kept, predicted, limited = map(int, matches[-1])
            self.log_msg.emit(f"  [Temporal] evaluated={seen} unchanged={kept} RIFE={predicted} limited={limited}")

    def _temporal_source(self, info, plan, consume):
        ep = self.hw.engines
        provider = next(vs_providers(self.hw,plan.route.gpu_index,APP_DIR),None)
        if not ep.vspipe or not provider:
            self.log_msg.emit("[Temporal] No compatible VapourSynth/RIFE provider")
            return -1
        label, backend = provider
        with tempfile.TemporaryDirectory(dir=resolve_work_root(self.settings.work_dir),prefix="restore-") as d:
            script = Path(d)/"temporal.vpy"
            script.write_text(source_script(ep,info.path,backend,VS_RIFE_VERSION,tenbit=plan.use_10bit,restore=self.settings.dpir),
                              encoding="utf8")
            self.log_msg.emit(f"  [Temporal] RIFE {VS_RIFE_VERSION} {label} · ±1/3/6 frames → {plan.encoder}")
            proc = subprocess.Popen([str(ep.vspipe),"-c","y4m",str(script),"-"],
                                    stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                    creationflags=CREATE_NO_WINDOW)
            self._reg(proc)
            errors = bytearray()
            drain = self._drain_pipe_async(proc.stderr,errors)
            try:
                rc = consume(proc.stdout)
                proc.stdout.close()
                if rc and proc.poll() is None:
                    proc.terminate()
                return proc.wait() or rc
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                self._unreg(proc)
                drain.join(timeout=1)
                self._log_temporal_counts(errors)
                if errors and proc.returncode:
                    self.log_msg.emit("[Temporal] "+errors[-700:].decode("utf8","replace"))

    def _rigaya_mosaic_pipe(self, cmd, idx, total, label, info, width, height, tenbit, upstream=None):
        # Native encoders have no FFmpeg filter graph. Feed Y4M without an intermediate encode.
        inputs = ["-f","yuv4mpegpipe","-i","-"] if upstream else ["-i",str(info.path)]
        ff = [str(self.hw.engines.ffmpeg),"-nostdin","-v","error",*inputs,"-map","0:V:0",
              "-vf",mosaic_filter(width,height,tenbit),"-strict","-1","-f","yuv4mpegpipe","-"]
        proc = subprocess.Popen(ff, stdin=upstream or subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
        self._reg(proc)
        errors = bytearray()
        drain = self._drain_pipe_async(proc.stderr,errors)
        try:
            pipe_cmd = cmd if upstream else [cmd[0],"--y4m","-i","-",*cmd[3:]]
            rc = self._run_rigaya_with_progress(pipe_cmd,idx,total,label,stdin_pipe=proc.stdout,
                                              expected_frames=int(info.duration*info.fps))
            proc.stdout.close()
            if rc and proc.poll() is None:
                proc.terminate()
            return proc.wait() or rc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            self._unreg(proc)
            drain.join(timeout=1)
            if errors:
                self.log_msg.emit("[Mosaic] "+errors[-300:].decode("utf8","replace"))

    def _amd_preflight(self, exe, info, plan, w, h, fps, folder):
        """Test the exact output dimensions and rate before launching a full Polaris job."""
        ep,s = self.hw.engines,self.settings
        devices = list(range(max(1,sum(g.vendor=="amd" for g in self.hw.gpus))))
        codecs = [plan.codec]
        if s.codec=="auto":
            codecs.extend(c for c in ("hevc","h264") if c!=plan.codec and c in ep.vceenc_codecs)
        with tempfile.TemporaryDirectory(dir=folder,prefix="vce-check-",ignore_cleanup_errors=True) as root:
            sample = Path(root)/"source.mp4"
            rc,_ = run_cmd([str(ep.ffmpeg),"-v","error","-i",str(info.path),"-t","1.2",
                        "-map","0:V:0","-an","-c:v","libx264","-preset","ultrafast","-pix_fmt","yuv420p",str(sample)],timeout=25)
            if rc or not sample.is_file():
                self.log_msg.emit("[AMD probe] Could not prepare sample. Keeping original route.")
                return None
            sample_info=probe_media(sample,ep.ffprobe)
            duration=sample_info.video_duration or sample_info.duration
            if duration<=0:return None
            for codec in codecs:
                for depth in ([True,False] if plan.use_10bit and codec!="h264" else [False]):
                    for dev in devices:
                        if self._cancel.is_set():return False
                        route=replace(plan.route,codec=codec,use_10bit=depth)
                        cand=replace(plan,route=route,codec=codec,use_10bit=depth)
                        out=Path(root)/f"probe_{codec}_{depth}_{dev}.mkv"
                        args=[str(exe),"-i",str(sample),"--device",str(dev)]
                        if route.interp_backend=="vce_frc":args+=["--vpp-frc"]
                        if (info.width,info.height)!=(w,h) or route.upscale_backend=="lanczos":
                            args+=["--output-res",f"{w}x{h}","--vpp-resize","algo=lanczos3"]
                        args+=build_rigaya_look_args(s,"vceenc",ep)
                        args+=build_rigaya_encode_args("vceenc",cand,s,False)+["-o",str(out)]
                        tag=f"[AMD probe] VCE device {dev} {codec} {10 if depth else 8}bit {w}x{h} @{fps:.3f}"
                        self.log_msg.emit(tag)
                        rc,diagnosis=run_cmd(args,timeout=30)
                        if rc or not out.is_file():
                            self.log_msg.emit(tag+" failed "+diagnosis[-380:])
                            continue
                        check=probe_media(out,ep.ffprobe)
                        rc,count=run_cmd([str(ep.ffprobe),"-v","error","-select_streams","v:0",
                            "-count_frames","-show_entries","stream=nb_read_frames","-of","csv=p=0",str(out)],timeout=15)
                        if (not rc and count.strip().isdigit() and check.valid and
                            (check.width,check.height,check.video_codec)==(w,h,codec) and
                            ("10" in check.pix_fmt)==depth and abs(check.fps-fps)<.2 and
                            abs(int(count.strip())-duration*fps)<=3 and int(count.strip())>=4):
                            self.log_msg.emit(tag+" verified "+count.strip()+" frames")
                            return cand,dev
                        self.log_msg.emit(tag+" rejected: format or decoded frame count mismatch")
        self.log_msg.emit("[AMD probe] No compatible output. Trying another route.")
        return False

    def _run_rigaya_zero_disk_pass(
        self,
        idx: int,
        total: int,
        info: MediaInfo,
        out_w: int,
        out_h: int,
        out_fps: float,
        plan: EncodePlan,
        out_path: Path,
    ) -> bool:
        route = plan.route
        exe = self._rigaya_exe(plan.encoder)
        if not exe:
            return False
        ep = self.hw.engines
        s = self.settings
        known_interp = (
            route.interp_backend in {"off", "nvvfx_framegen", "nvencc_fruc", "vce_frc"}
            or route.interp_backend.endswith("_rife_ov")
        )
        if out_fps > info.fps + 0.5 and not known_interp:
            # e.g. BFRC fallback landing here with interp_backend=bfrc_afm:
            # no branch below would interpolate, silently duplicating fps.
            self.log_msg.emit(
                f"  [Zero-Disk] interp backend '{route.interp_backend}' cannot interpolate "
                f"{info.fps:.3f}->{out_fps:.3f} fps here — skipping to an interpolating path"
            )
            return False
        work_root = resolve_work_root(s.work_dir)
        selected_device=None
        if (plan.encoder=="vceenc" and route.interp_backend in {"off","vce_frc"}
                and not s.temporal and not s.mosaic and info.duration>=4
                and any(g.arch_tier=="AMD_POLARIS_LEGACY" for g in self.hw.gpus)):
            verified=self._amd_preflight(exe,info,plan,out_w,out_h,out_fps,work_root)
            if verified is False:return False
            if verified is not None:
                plan,selected_device=verified
                route=plan.route
        tmp_vid = work_root / f"zd_{plan.encoder}_{os.getpid()}_{int(time.time())}.mkv"
        fps_str = f"{out_fps:.3f}".rstrip("0").rstrip(".")

        # Attempt ladder: RIFE-OV first (quality), then simplify encoder flags,
        # then hardware FRUC/FrameGen so a missing model/DLL never kills a job.
        # RIFE-OV only accepts yuv420 (8/16-bit); NGX VSR / Anime4K upscale
        # promotes the VPP chain to yuv444 16-bit and rife-ov rejects it
        # (observed 2026-12-25). Force --output-csp yuv420, and if that is
        # not enough retry RIFE-OV with lanczos resize (stays yuv420).
        is_rife_ov = route.interp_backend.endswith("_rife_ov")
        attempts: list[tuple[str, bool, str, bool]] = [
            (route.interp_backend, True, route.upscale_backend, is_rife_ov),
            (route.interp_backend, False, route.upscale_backend, is_rife_ov),
        ]
        if is_rife_ov:
            # Same yuv444 trap on QSVEnc/VCEEnc: Anime4K shader upscale also
            # promotes the chain; lanczos retry keeps yuv420 for rife-ov.
            # VSR/Anime4K upscale + rife-ov is a known yuv444 failure
            # (RTX 5070 log 2026-12-25); go straight to lanczos + pad.
            attempts = [
                (route.interp_backend, True, "lanczos", True),
            ]
            if route.interp_backend == "nvencc_rife_ov":
                attempts.append(("nvencc_fruc" if ep.nvencc_has_fruc else "nvvfx_framegen", True, route.upscale_backend, False))
            elif route.interp_backend == "vce_rife_ov" and ep.vceenc_has_frc:
                attempts.append(("vce_frc", True, route.upscale_backend, False))
            # qsv_rife_ov has no hardware fallback: failing the pass drops
            # to the Vulkan RIFE chunk path instead of silent low quality.
        try:
            for attempt_idx, (interp_be, high_eff, upscale_be, force_csp420) in enumerate(attempts):
                raw_retry = selected_device is None and plan.encoder=="vceenc" and not high_eff and plan.codec in ("hevc","h264")
                tmp_vid = tmp_vid.with_suffix("."+plan.codec if raw_retry else ".mkv")
                if raw_retry:
                    self.log_msg.emit("[AMD] Bypassing VCEEncC container writer. FFmpeg will mux the elementary stream.")
                cmd = [str(exe), "-i", str(info.path)]
                if selected_device is not None:
                    cmd+=["--device",str(selected_device)]
                    high_eff=False
                    if attempt_idx:break
                if interp_be == "nvvfx_framegen":
                    cmd += ["--vpp-nvvfx-framegen"]
                elif interp_be == "nvencc_fruc":
                    cmd += ["--vpp-fruc", f"fps={fps_str}"]
                elif interp_be.endswith("_rife_ov"):
                    rate = f"multi={_rife_ov_multi(out_fps, info.fps)}"
                    if ep.onnx_model_dir is not None:
                        cmd += ["--vpp-onnx-model-dir", str(ep.onnx_model_dir)]
                    cmd += ["--vpp-rife-ov", f"model=rife_v4_6,{rate}"]
                elif interp_be == "vce_frc":
                    cmd += ["--vpp-frc"]

                # RIFE-OV interpolates at SOURCE resolution (user choice
                # 2026-12-25): ~45% of the pixels vs upscaling first, then
                # the pipe crops the pad and lanczos-upscales to output.
                defer_upscale = (
                    interp_be.endswith("_rife_ov") and upscale_be == "lanczos"
                    and (out_w, out_h) != (info.width, info.height)
                )
                pad_r = pad_b = 0
                if interp_be.endswith("_rife_ov"):
                    # RIFE requires multiple-of-32 frame dims (1920x1080 fails).
                    fw, fh = (info.width, info.height) if (defer_upscale or upscale_be == "off") else (out_w, out_h)
                    pad_r = (-fw) % 32
                    pad_b = (-fh) % 32
                    if pad_r or pad_b or defer_upscale:
                        cmd += ["--vpp-pad", f"0,0,{pad_r},{pad_b}"]
                if upscale_be == "ngx_vsr":
                    cmd += ["--output-res", f"{out_w}x{out_h}", "--vpp-resize", "algo=ngx-vsr,vsr-quality=4"]
                elif upscale_be == "anime4k":
                    cmd += ["--vpp-anime4k-shader", "--output-res", f"{out_w}x{out_h}"]
                elif upscale_be == "lanczos" and not defer_upscale:
                    cmd += ["--output-res", f"{out_w}x{out_h}", "--vpp-resize", "algo=lanczos3"]
                elif not defer_upscale and (out_w, out_h) != (info.width, info.height):
                    # Downscale (or upscaler=off): without --output-res the
                    # output silently stays at source resolution.
                    cmd += ["--output-res", f"{out_w}x{out_h}", "--vpp-resize", "algo=lanczos3"]

                cmd += build_rigaya_look_args(s, plan.encoder, ep)
                cmd += build_rigaya_encode_args(plan.encoder, plan, s, high_eff)
                if force_csp420:
                    cmd += ["--output-csp", "yuv420"]
                cmd += ["-o", str(tmp_vid)]

                route_lbl = route.route_label_ko if self.lang == "ko" else route.route_label_en
                self._report_engine(plan, interp_be, upscale_be)
                if s.temporal:
                    pipe_cmd = [cmd[0],"--y4m","-i","-",*cmd[3:]]
                    rc = self._temporal_source(info,plan,lambda stream: self._run_rigaya_with_progress(
                        pipe_cmd,idx,total,route_lbl,stdin_pipe=stream,expected_frames=int(info.duration*out_fps)))
                elif s.mosaic:
                    rc = self._rigaya_mosaic_pipe(cmd,idx,total,route_lbl,info,info.width,info.height,
                                                  plan.use_10bit and "10" in info.pix_fmt)
                else:
                    rc = self._run_rigaya_with_progress(cmd, idx, total, route_lbl)
                if self._cancel.is_set():
                    return False
                if rc == 0 and tmp_vid.is_file() and tmp_vid.stat().st_size > 1024:
                    if raw_retry:
                        # Elementary streams have no container timestamps. Verify frame count
                        # before assigning the requested rate to avoid silent A/V drift.
                        rc_count, count = run_cmd([str(ep.ffprobe),"-v","error","-count_packets",
                            "-select_streams","v:0","-show_entries","stream=nb_read_packets",
                            "-of","csv=p=0",str(tmp_vid)],timeout=180)
                        duration = info.video_duration or info.duration
                        if rc_count or not count.strip().isdigit() or abs(int(count.strip())-duration*out_fps)>max(3,duration*.06):
                            self.log_msg.emit("[AMD] Elementary stream length mismatch. Trying next route.")
                            tmp_vid.unlink(missing_ok=True)
                            continue
                    elif interp_be == "vce_frc":
                        actual = probe_media(tmp_vid,ep.ffprobe)
                        if not actual.valid or abs(actual.fps-out_fps) > .1:
                            self.log_msg.emit(f"[AMD FRC] Expected {out_fps:.3f}, received {actual.fps:.3f} fps. Trying fallback.")
                            tmp_vid.unlink(missing_ok=True)
                            continue
                    return self._remux_with_original(tmp_vid, info.path, out_path, info, crop_right=pad_r, crop_bottom=pad_b, codec=plan.codec)
                tmp_vid.unlink(missing_ok=True)
                if attempt_idx + 1 < len(attempts):
                    nxt = attempts[attempt_idx + 1]
                    self.log_msg.emit(
                        f"  [{plan.encoder}] Retrying Zero-Disk GPU pass "
                        f"(interp={nxt[0]}, look={'on' if nxt[1] else 'off'}, up={nxt[2]})..."
                    )
            return False
        finally:
            tmp_vid.unlink(missing_ok=True)

    def _run_vspipe_ram_pipe(
        self,
        idx: int,
        total: int,
        info: MediaInfo,
        out_w: int,
        out_h: int,
        out_fps: float,
        plan: EncodePlan,
        out_path: Path,
    ) -> bool:
        ep = self.hw.engines
        assert ep.ffmpeg is not None
        if not ep.vspipe:
            self.log_msg.emit("  [vs-mlrt] vspipe not found")
            return False
        s = self.settings
        route = plan.route
        work_root = resolve_work_root(s.work_dir)
        vpy_path = work_root / f"celscale_pipe_{os.getpid()}_{int(time.time())}.vpy"
        tmp_vid = work_root / f"vs_out_{os.getpid()}_{int(time.time())}.mkv"

        src_esc = str(info.path.resolve()).replace("\\", "\\\\").replace("'", "\\'")
        if ep.vs_source_plugin == "bs":
            src_line = f"clip = core.bs.VideoSource(source='{src_esc}')"
        elif ep.vs_source_plugin == "lsmas":
            src_line = f"clip = core.lsmas.LWLibavSource(source='{src_esc}')"
        else:
            _cache = str((Path(tempfile.gettempdir()) / f"celscale_ffindex_{abs(hash(str(info.path)))}.ffindex")).replace("\\", "/")
            src_line = f"clip = core.ffms2.Source(source='{src_esc}', cachefile={_cache!r})"

        # vs-mlrt RIFE accepts multi as int or fractions.Fraction
        # (Union[int, Fraction] since 2023), so pass the exact ratio:
        # 23.976 -> 59.94 is Fraction(5, 2), not round() = 2 (= 47.952).
        # multi must be >= 2 in vs-mlrt, so sub-2x targets fall back to
        # the chunk path, which handles arbitrary frame counts via -n.
        multi_frac = Fraction(out_fps / max(0.5, info.fps)).limit_denominator(1001)
        if multi_frac < 2:
            self.log_msg.emit(
                f"  [vs-mlrt] {info.fps:.3f}->{out_fps:.3f} fps is {float(multi_frac):.3f}x (<2x); "
                "vs-mlrt RIFE requires multi>=2 — falling back to chunk RIFE"
            )
            return False
        out_fps_frac = Fraction(out_fps).limit_denominator(1001)
        self.log_msg.emit(
            f"  [vs-mlrt] RIFE v{VS_RIFE_VERSION} multi=Fraction({multi_frac.numerator}, {multi_frac.denominator}) "
            f"({info.fps:.3f} -> {out_fps:.3f} fps)"
        )
        nv_gpus = [g for g in self.hw.gpus if g.vendor == "nvidia"]
        cuda_dev_id = next((i for i, g in enumerate(nv_gpus) if g.index == route.gpu_index), 0)
        from celscale_adaptive import engine_cache
        cache_dir = str(engine_cache(APP_DIR))
        be_map = {
            "vsmlrt_trt": f"BackendV2.TRT(fp16=True, device_id={cuda_dev_id}, engine_folder={cache_dir!r})",
            "vsmlrt_dml": f"BackendV2.ORT_DML(fp16=True, device_id={route.gpu_index})",
            "vsmlrt_ov": "BackendV2.OV_GPU(fp16=True)",
        }
        be_expr = be_map.get(route.interp_backend, f"BackendV2.ORT_DML(fp16=True, device_id={route.gpu_index})")
        out_fmt = "vs.YUV420P10" if plan.use_10bit else "vs.YUV420P8"
        upscale = ""
        if route.upscale_backend in ep.vs_upscalers:
            # Stay in floating point RGB between networks. Resize before the Y4M
            # transfer so e.g. 720p -> 1080p does not pipe a full 1440p clip.
            tile = max(64, (route.tile_size // 8) * 8) if route.tile_size > 0 else 512
            tiles = f"tilesize=({tile}, {tile}), " if min(info.width, info.height) >= tile else ""
            if route.upscale_backend == "realcugan":
                upscale = ("from vsmlrt import CUGAN\n"
                           f"clip = CUGAN(clip, scale=2, noise={int(s.cugan_denoise)}, {tiles}backend={be_expr})\n")
            else:
                upscale = ("from vsmlrt import RealESRGAN, RealESRGANModel\n"
                           f"clip = RealESRGAN(clip, model=RealESRGANModel.animevideo_xsx2, {tiles}backend={be_expr})\n")
            if (out_w, out_h) != (info.width * 2, info.height * 2):
                upscale += f"clip = core.resize.Lanczos(clip, {out_w}, {out_h})\n"
            self.log_msg.emit(f"  [AI] RIFE → {route.upscale_backend} 2x → {out_w}x{out_h} → {plan.encoder}")

        ffms2_dll = next((str(c) for c in ep.vspipe.parent.rglob("*ffms2*.dll") if "win32" not in str(c) and "x86" not in str(c)), "")
        load_line = f"core.std.LoadPlugin({ffms2_dll!r})\n" if ffms2_dll and ep.vs_source_plugin not in {"bs", "lsmas"} else ""
        ak_dll = next((str(c) for c in ep.vspipe.parent.rglob("*akarin*.dll") if "win32" not in str(c) and "x86" not in str(c)), "")
        if ak_dll:
            load_line += f"core.std.LoadPlugin({ak_dll!r})\n"
        mf_dll = next((str(c) for c in ep.vspipe.parent.rglob("*MiscFilters*.dll") if "win64" in str(c) or "x64" in str(c)), "")
        if mf_dll:
            load_line += f"core.std.LoadPlugin({mf_dll!r})\n"
        if load_line:
            self.log_msg.emit(f"  [vs-mlrt] LoadPlugin {ffms2_dll} {ak_dll}")
        recover = ""
        if s.temporal:
            provider = next(vs_providers(self.hw,route.gpu_index,APP_DIR),None)
            if not provider:
                return False
            recover = filter_script(provider[1],VS_RIFE_VERSION,s.dpir)
            self.log_msg.emit(f"  [Temporal] RIFE {VS_RIFE_VERSION} {provider[0]} · ±1/3/6 frames before interpolation")
        vpy_code = (
            "import vapoursynth as vs\n"
            "from fractions import Fraction\n"
            "from vsmlrt import RIFE, RIFEModel, BackendV2\n"
            "core = vs.core\n"
            f"{load_line}"
            f"{src_line}\n"
            f"{recover}"
            "if hasattr(core, 'misc'): clip = core.misc.SCDetect(clip, threshold=0.15)\n"
            "clip = core.resize.Bicubic(clip, format=vs.RGBH, matrix_in_s='709')\n"
            f"_pw = ((clip.width + 31) // 32) * 32; _ph = ((clip.height + 31) // 32) * 32\n"
            "clip = core.resize.Point(clip, _pw, _ph, src_width=_pw, src_height=_ph)\n"
            f"clip = RIFE(clip, multi=Fraction({multi_frac.numerator}, {multi_frac.denominator}), "
            # v4.6 produced crosshatching on interpolated frames of flat gradients.
            f"model=RIFEModel.v{VS_RIFE_VERSION.replace('.', '_')}, backend={be_expr})\n"
            f"clip = core.std.AssumeFPS(clip, fpsnum={out_fps_frac.numerator}, fpsden={out_fps_frac.denominator})\n"
            f"clip = core.std.Crop(clip, right=_pw - {info.width}, bottom=_ph - {info.height})\n"
            f"{upscale}"
            f"clip = core.resize.Bicubic(clip, format={out_fmt}, matrix_s='709')\n"
            "clip.set_output()\n"
        )
        vpy_path.write_text(vpy_code, encoding="utf-8")

        self._report_engine(plan, route.interp_backend, route.upscale_backend)
        self.log_msg.emit("  [vs-mlrt] starting pipe (first run builds TensorRT engine, may take minutes)...")
        try:
            vs_proc = subprocess.Popen(
                [str(ep.vspipe), "-c", "y4m", str(vpy_path), "-"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=CREATE_NO_WINDOW,
            )
            assert vs_proc.stdout is not None
            self._reg(vs_proc)
            vs_err_b = bytearray()
            vs_drain = self._drain_pipe_async(vs_proc.stderr, vs_err_b) if vs_proc.stderr else None

            def _finish_vspipe() -> tuple[int, str]:
                if vs_proc.stdout:
                    vs_proc.stdout.close()
                rc = vs_proc.wait()
                self._unreg(vs_proc)
                if vs_drain:
                    vs_drain.join(timeout=2)
                if s.temporal:
                    self._log_temporal_counts(vs_err_b)
                return rc, bytes(vs_err_b).decode("utf-8", "replace")

            if plan.encoder in {"nvencc", "qsvenc", "vceenc"} and self._rigaya_exe(plan.encoder):
                exe = self._rigaya_exe(plan.encoder)
                assert exe is not None
                enc_cmd = [str(exe), "--y4m", "-i", "-"]
                if route.upscale_backend == "anime4k_shader" and ep.nvencc_anime_shader:
                    enc_cmd += ["--vpp-libplacebo-shader", f"shader={ep.nvencc_anime_shader},res={out_w}x{out_h}"]
                elif route.upscale_backend == "ngx_vsr" and plan.encoder == "nvencc":
                    enc_cmd += ["--output-res", f"{out_w}x{out_h}", "--vpp-resize", "algo=ngx-vsr,vsr-quality=4"]
                elif route.upscale_backend == "anime4k":
                    enc_cmd += ["--vpp-anime4k-shader", "--output-res", f"{out_w}x{out_h}"]
                elif not upscale:
                    enc_cmd += ["--output-res", f"{out_w}x{out_h}", "--vpp-resize", "algo=lanczos3"]
                enc_cmd += build_rigaya_look_args(s, plan.encoder, ep)
                enc_cmd += build_rigaya_encode_args(plan.encoder, plan, s, high_eff=True)
                enc_cmd += ["-o", str(tmp_vid)]

                if s.mosaic:
                    mw,mh = (out_w,out_h) if upscale else (info.width,info.height)
                    rc_enc = self._rigaya_mosaic_pipe(enc_cmd,idx,total,route.interp_backend,
                        replace(info,fps=out_fps),mw,mh,plan.use_10bit,vs_proc.stdout)
                else:
                    rc_enc = self._run_rigaya_with_progress(enc_cmd, idx, total, f"RAM Pipe ({route.interp_backend})", stdin_pipe=vs_proc.stdout, expected_frames=int(info.duration * out_fps))
                rc_vs, vs_err = _finish_vspipe()
                if rc_enc == 0 and rc_vs == 0 and tmp_vid.is_file() and tmp_vid.stat().st_size > 1024:
                    return self._remux_with_original(tmp_vid, info.path, out_path, info)
                if vs_err.strip():
                    self.log_msg.emit(f"  [vspipe ERR] {vs_err[-500:]}")
                return False

            vf = build_full_vf(out_w, out_h, s, ep, skip_scale=bool(upscale))
            ff_cmd = [
                str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                "-progress", "pipe:1", "-nostats",
                "-f", "yuv4mpegpipe", "-i", "-",
                "-i", str(info.path),
                "-map", "0:v:0", "-map", "1:a?",
            ]
            if s.container == "mkv":
                ff_cmd += ["-map", "1:s?", "-map", "1:t?", "-map_chapters", "1", "-c:a", "copy", "-c:s", "copy"]
            else:
                all_safe = all(ac in MP4_SAFE_AUDIO for ac in info.audio_codecs) if info.audio_codecs else True
                ff_cmd += ["-c:a", "copy" if all_safe else "aac"]
                if not all_safe:
                    ff_cmd += ["-b:a", "192k"]
            ff_cmd += ["-vf", vf, *build_ff_encoder_args(plan, s.content_type, high_eff=True)]
            if s.container == "mp4":
                ff_cmd += ["-movflags", "+faststart"]
            ff_cmd += [str(out_path)]

            rc_ff = self._run_ffmpeg_progress(ff_cmd, info.duration, idx, total, plan, stdin_pipe=vs_proc.stdout, label_override=route.interp_backend)
            rc_vs, vs_err = _finish_vspipe()
            if rc_ff == 0 and rc_vs == 0 and out_path.is_file() and out_path.stat().st_size > 1024:
                return True
            out_path.unlink(missing_ok=True)
            if vs_err.strip():
                self.log_msg.emit(f"  [vspipe ERR] {vs_err[-500:]}")
            return False
        finally:
            _vs = locals().get("vs_proc")
            if _vs is not None and _vs.poll() is None:
                try:
                    _vs.terminate()
                except OSError:
                    pass
                self._unreg(_vs)
            vpy_path.unlink(missing_ok=True)
            tmp_vid.unlink(missing_ok=True)

    def _encode_chunk(
        self,
        out_mkv: Path,
        fps: float,
        out_w: int,
        out_h: int,
        plan: EncodePlan,
        use_nvencc_vsr: bool,
        frames_dir: Optional[Path] = None,
        direct_video: Optional[Path] = None,
        frame_size=None,
    ) -> int:
        ep = self.hw.engines
        assert ep.ffmpeg is not None
        s = self.settings
        fps_str = f"{fps:.6f}".rstrip("0").rstrip(".")

        def vf_for(high_eff: bool) -> str:
            fw,fh = frame_size if use_nvencc_vsr and frame_size else (out_w,out_h)
            return build_full_vf(fw, fh, s, ep,
                                 skip_scale=(use_nvencc_vsr and ep.nvencc_has_vsr),
                                 include_look=True)

        if plan.encoder in {"nvencc", "qsvenc", "vceenc"} and self._rigaya_exe(plan.encoder):
            exe = self._rigaya_exe(plan.encoder)
            assert exe is not None
            for high_eff in (True, False):
                rig_cmd = [str(exe)]
                if direct_video is not None:
                    rig_cmd += ["-i", str(direct_video)]
                    rig_cmd += build_rigaya_look_args(s, plan.encoder, ep)
                    if use_nvencc_vsr and plan.encoder == "nvencc":
                        rig_cmd += ["--output-res", f"{out_w}x{out_h}", "--vpp-resize", "algo=ngx-vsr,vsr-quality=4"]
                    else:
                        rig_cmd += ["--output-res", f"{out_w}x{out_h}", "--vpp-resize", "algo=lanczos3"]
                    ff_proc = None
                else:
                    assert frames_dir is not None
                    y4m_pix = "yuv420p10le" if plan.use_10bit else "yuv420p"
                    ff_cmd = [
                        str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                        "-framerate", fps_str, "-start_number", "1", "-i", str(frames_dir / "%08d.png"),
                        "-vf", f"{vf_for(high_eff)},format={y4m_pix}", "-strict", "-1", "-f", "yuv4mpegpipe", "-",
                    ]
                    ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
                    rig_cmd += ["--y4m", "-i", "-"]
                    if use_nvencc_vsr and plan.encoder == "nvencc":
                        rig_cmd += ["--output-res", f"{out_w}x{out_h}", "--vpp-resize", "algo=ngx-vsr,vsr-quality=4"]

                if plan.encoder == "vceenc" and plan.vce_device is not None:
                    rig_cmd += ["--device", str(plan.vce_device)]
                    high_eff = False
                rig_cmd += build_rigaya_encode_args(plan.encoder, plan, s, high_eff)
                rig_cmd += ["-o", str(out_mkv)]

                if ff_proc is not None:
                    assert ff_proc.stdout is not None
                    self._reg(ff_proc)
                    ff_err_b = bytearray()
                    ff_drain = self._drain_pipe_async(ff_proc.stderr, ff_err_b) if ff_proc.stderr else None
                    rig_proc = subprocess.Popen(rig_cmd, stdin=ff_proc.stdout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW)
                    ff_proc.stdout.close()
                    self._reg(rig_proc)
                    out_b, _ = rig_proc.communicate()
                    rc1 = ff_proc.wait()
                    self._unreg(ff_proc)
                    self._unreg(rig_proc)
                    if ff_drain:
                        ff_drain.join(timeout=2)
                    if rc1 != 0 and ff_err_b:
                        out_b = (out_b or b"") + bytes(ff_err_b)
                    rc_final = rig_proc.returncode or rc1
                else:
                    rig_proc = subprocess.Popen(rig_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW)
                    self._reg(rig_proc)
                    out_b, _ = rig_proc.communicate()
                    self._unreg(rig_proc)
                    rc_final = rig_proc.returncode

                if self._cancel.is_set():
                    return -1
                if rc_final == 0:
                    return 0
                if not high_eff:
                    self.log_msg.emit(f"[{plan.encoder} ERR] rc={rc_final}\n{out_b.decode('utf-8', 'replace')[-450:]}")
                    return rc_final
            return -1

        for high_eff in (True, False):
            cmd = [str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error"]
            if direct_video is not None:
                cmd += ["-i", str(direct_video), "-map", "0:v:0"]
            else:
                assert frames_dir is not None
                cmd += ["-framerate", fps_str, "-start_number", "1", "-i", str(frames_dir / "%08d.png")]
            cmd += ["-vf", vf_for(high_eff)]
            cmd += build_ff_encoder_args(plan, s.content_type, high_eff)
            cmd += [str(out_mkv)]
            rc = self._run_monitored(cmd)
            if self._cancel.is_set():
                return -1
            if rc == 0:
                return 0
            if high_eff:
                self.log_msg.emit(f"  [{plan.encoder}] Retrying with standard compatibility flags...")
        return -1

    def _build_output_path(self, src: Path, plan: EncodePlan) -> Path:
        s = self.settings
        ext = f".{s.container}"
        tag = f"_{s.res_preset}_{plan.codec}_celscale"
        out_dir = Path(s.output_dir) if s.output_dir.strip() else src.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        cand = out_dir / f"{src.stem}{tag}{ext}"
        idx = 1
        while cand.is_symlink() or cand.exists() or cand.resolve() == src.resolve():
            cand = out_dir / f"{src.stem}{tag}_{idx}{ext}"
            idx += 1
        return cand

    def _run_direct_pass(self, idx: int, total: int, info: MediaInfo, out_w: int, out_h: int, out_fps: float, plan: EncodePlan, out_path: Path) -> tuple[bool, str]:
        ep = self.hw.engines
        assert ep.ffmpeg is not None
        s = self.settings
        if plan.encoder in {"nvencc", "qsvenc", "vceenc"} and self._rigaya_exe(plan.encoder):
            ok = self._run_rigaya_zero_disk_pass(idx, total, info, out_w, out_h, out_fps, plan, out_path)
            if ok:
                return True, ""
            return False, f"{plan.encoder} direct encode failed"

        motion = out_fps > info.fps + 0.5
        self._report_engine(plan, "minterpolate" if motion else "off",
                            "lanczos" if (out_w, out_h) != (info.width, info.height) else "off")
        vf = build_full_vf(out_w, out_h, s, ep, out_fps=None if motion else out_fps, src_fps=info.fps)
        if motion:
            # Feed extra frames for the motion estimator's lookahead, then trim.
            self.log_msg.emit("  [FFmpeg] CPU motion interpolation + Lanczos")
            vf = (f"tpad=stop=3:stop_mode=clone,minterpolate=fps={out_fps:.8f}:mi_mode=mci:"
                  f"mc_mode=aobmc:me_mode=bidir:vsbmc=1,trim=duration={info.duration:.8f}," + vf)
        for high_eff in (True, False):
            cmd = [
                str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                "-progress", "pipe:1", "-nostats",
                "-i", str(info.path), "-map", "0:V:0", "-map", "0:a?",
            ]
            if s.container == "mkv":
                cmd += ["-map", "0:s?", "-map", "0:t?", "-map_chapters", "0", "-c:a", "copy", "-c:s", "copy", "-c:t", "copy"]
            else:
                all_safe = all(ac in MP4_SAFE_AUDIO for ac in info.audio_codecs) if info.audio_codecs else True
                cmd += ["-c:a", "copy" if all_safe else "aac"]
                if not all_safe:
                    cmd += ["-b:a", "192k"]
            cmd += ["-vf", vf, *build_ff_encoder_args(plan, s.content_type, high_eff)]
            if s.container == "mp4":
                cmd += ["-movflags", "+faststart"]
            cmd += [str(out_path)]
            if s.temporal:
                left = cmd.index("-i")
                right = cmd.index("-vf")
                inputs = ["-f","yuv4mpegpipe","-i","-","-i",str(info.path),"-map","0:v:0","-map","1:a?"]
                options = cmd[left+6:right]
                options = [{"0:s?":"1:s?", "0:t?":"1:t?"}.get(v,v) for v in options]
                if "-map_chapters" in options:
                    options[options.index("-map_chapters")+1] = "1"
                cmd = cmd[:left]+inputs+options+cmd[right:]
                rc = self._temporal_source(info,plan,lambda stream: self._run_ffmpeg_progress(
                    cmd,info.duration,idx,total,plan,stdin_pipe=stream))
            else:
                rc = self._run_ffmpeg_progress(cmd, info.duration, idx, total, plan)
            if self._cancel.is_set():
                out_path.unlink(missing_ok=True)
                return False, "Canceled"
            if rc == 0 and out_path.is_file():
                return True, ""
            if high_eff:
                self.log_msg.emit(f"  [{plan.encoder}] Retrying single-pass with standard flags...")
        return False, "Direct encode failed"

    def _polaris_rife_encoder(self, plan, w, h, fps, folder, *, avs=None, filters=None):
        """Probe VCE independently from AMF FRC with already interpolated Y4M frames."""
        ep, settings = self.hw.engines, self.settings
        if (settings.encoder_choice not in ("auto","vceenc") or plan.codec not in ("h264","hevc")
                or not ep.vceenc or plan.codec not in ep.vceenc_codecs
                or not any(g.arch_tier=="AMD_POLARIS_LEGACY" for g in self.hw.gpus)):
            return plan
        # Device ordinals belong to VCEEncC, not to Vulkan.
        ndev=max(1,sum(g.vendor=="amd" for g in self.hw.gpus))
        with tempfile.TemporaryDirectory(dir=folder,prefix="polaris-",ignore_cleanup_errors=True) as root:
            src=Path(root)/"probe.y4m"
            # Bounded moving pattern. Do not infer 60 fps capability from a 30 fps success.
            if shutil.disk_usage(root).free < w*h*24+64*1024**2:
                return plan
            inp=(["-f","avisynth","-i",str(avs),"-an","-vf",filters] if avs else
                 ["-f","lavfi","-i",f"testsrc2=size={w}x{h}:rate={fps:.8f}"])
            rc,err=run_cmd([str(ep.ffmpeg),"-v","error",*inp,"-frames:v","12",
                            "-pix_fmt","yuv420p",str(src)],timeout=45 if avs else 15)
            if rc:self.log_msg.emit("[Polaris] Y4M source failed "+err[-320:])
            if rc or not src.is_file():return plan
            for dev in range(ndev):
                if self._cancel.is_set():return plan
                candidate=replace(plan,encoder="vceenc",use_10bit=False,use_uhq=False,vce_device=dev,
                    route=replace(plan.route,encoder="vceenc",use_10bit=False,use_uhq=False,interp_backend="bfrc_afm" if avs or plan.route.route_id=="bfrc_dshow" else "rife_ncnn"))
                dst=Path(root)/f"test{dev}.mkv"
                args=[str(ep.vceenc),"--y4m","-i",str(src),"--device",str(dev),
                      *build_rigaya_encode_args("vceenc",candidate,settings,False),"-o",str(dst)]
                rc,err=run_cmd(args,timeout=25)
                desc=f"[Polaris] VCE {dev} {plan.codec} 8-bit, Y4M {w}x{h} @{fps:.3f}"
                if rc or not dst.is_file():
                    self.log_msg.emit(desc+" failed "+err[-320:])
                    continue
                info=probe_media(dst,ep.ffprobe)
                rc,count=run_cmd([str(ep.ffprobe),"-v","error","-count_frames","-select_streams","v:0",
                    "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(dst)],timeout=15)
                if (not rc and count.strip()=="12" and info.valid and abs(info.fps-fps)<.2 and
                        (info.width,info.height,info.video_codec,info.pix_fmt)==(w,h,plan.codec,"yuv420p")):
                    self.log_msg.emit(desc+" verified 12/12. External interpolation, AMF FRC disabled.")
                    return candidate
                self.log_msg.emit(desc+" rejected invalid format or frame count")
        self.log_msg.emit("[Polaris] VCE probe failed. Keeping the original encoder.")
        return plan

    def _run_ncnn_chunked(self, idx: int, total: int, info: MediaInfo, out_w: int, out_h: int, out_fps: float, plan: EncodePlan, out_path: Path) -> tuple[bool, str]:
        if self.settings.temporal:
            return False,"Temporal restoration unavailable on chunk fallback"
        ep = self.hw.engines
        assert ep.ffmpeg and ep.ffprobe
        s = self.settings
        route = plan.route
        scale_factor = compute_upscale_factor(info.width, info.height, out_w, out_h)

        use_rife = (out_fps > info.fps + 0.5) and (ep.rife is not None)
        use_esrgan = (route.upscale_backend == "realesrgan") and (scale_factor > 1) and (ep.realesrgan is not None)
        use_cugan = (route.upscale_backend == "realcugan") and (scale_factor > 1) and (ep.realcugan is not None)
        if out_fps > info.fps + 0.5 and not use_rife:
            return False, "RIFE unavailable"
        if not (use_esrgan or use_cugan) and scale_factor > 1 and route.upscale_backend not in {"ngx_vsr", "lanczos", "off"}:
            if ep.realesrgan:
                use_esrgan = True
            elif ep.realcugan:
                use_cugan = True
        use_nvencc_vsr = (route.upscale_backend == "ngx_vsr") and (plan.encoder == "nvencc") and ep.nvencc_has_vsr and (scale_factor > 1)

        if not (use_rife or use_esrgan or use_cugan):
            return self._run_direct_pass(idx, total, info, out_w, out_h, out_fps, plan, out_path)

        work_root = resolve_work_root(s.work_dir)
        if use_rife:
            plan = self._polaris_rife_encoder(plan,out_w,out_h,out_fps,work_root)
            route = plan.route
        eff_chunk_sec = compute_optimal_chunk_sec(info, out_w, out_h, out_fps, work_root, route.chunk_sec, s.chunk_sec)
        self.log_msg.emit(
            f"  [Dynamic Chunk] Effective chunk={eff_chunk_sec}s "
            f"(mode={'manual' if s.chunk_sec > 0 else 'auto balanced'}, hw_base={route.chunk_sec}s)"
        )

        look_desc = ",".join(build_look_filters(s, ep, scope="encode")) or "none"
        if s.temporal:
            look_desc = "temporal_rife" if look_desc=="none" else look_desc+" + temporal_rife"
        if s.mosaic:
            look_desc = "mosaic_auto" if look_desc == "none" else look_desc + " + mosaic_auto"
        try:
            src_mtime_ns = info.path.stat().st_mtime_ns
        except OSError:
            src_mtime_ns = 0
        eff_rife_model = s.rife_model if s.rife_model in ep.rife_models else (ep.rife_models[0] if ep.rife_models else "")
        actual_up = ("realesrgan" if use_esrgan else "realcugan" if use_cugan else "ngx_vsr"
                     if use_nvencc_vsr else "lanczos" if (out_w, out_h) != (info.width, info.height) else "off")
        self._report_engine(plan, "rife_ncnn" if use_rife else "off", actual_up, eff_rife_model)
        sig_raw = (
            f"{info.path}|{info.file_size_bytes}|{src_mtime_ns}|{out_w}x{out_h}|{out_fps:.3f}|"
            f"{s.content_type}|{route.upscale_backend}|{plan.codec}|{plan.cq_value}|{plan.encoder}|"
            f"{route.gpu_index}|{eff_chunk_sec}|{look_desc}|{plan.rate_mode}|{plan.video_kbps}|"
            f"{plan.use_10bit}|{eff_rife_model}" + (f"|vce={plan.vce_device}" if plan.vce_device is not None else "")
        )
        job_hash = hashlib.md5(sig_raw.encode("utf-8")).hexdigest()[:10]
        job_dir = work_root / f"job_{job_hash}"
        src_chunks_dir = job_dir / "src_chunks"
        enc_chunks_dir = job_dir / "enc_chunks"
        f_in, f_rife, f_up = job_dir / "f_in", job_dir / "f_rife", job_dir / "f_up"
        src_chunks_dir.mkdir(parents=True, exist_ok=True)
        enc_chunks_dir.mkdir(parents=True, exist_ok=True)

        # Resume manifest: a chunk is reused only if it was recorded
        # complete (size + sha256) under a manifest matching every
        # setting that affects its bytes. A killed encode/split leaves
        # files with no (or a stale) entry, so they are redone instead
        # of silently muxing a truncated chunk.
        manifest_path = job_dir / "manifest.json"
        manifest_expected = {
            "version": 1,
            "source_path": str(info.path),
            "source_size": info.file_size_bytes,
            "source_mtime_ns": src_mtime_ns,
            "out_w": out_w, "out_h": out_h, "out_fps": round(out_fps, 6),
            "content_type": s.content_type,
            "upscale_backend": route.upscale_backend,
            "interp_backend": route.interp_backend,
            "codec": plan.codec, "cq_value": plan.cq_value,
            "encoder": plan.encoder, "gpu_index": route.gpu_index,
            "chunk_sec": eff_chunk_sec, "look": look_desc,
            "rate_mode": plan.rate_mode, "video_kbps": plan.video_kbps,
            "use_10bit": bool(plan.use_10bit),
            "rife_model": eff_rife_model,
            "use_rife": bool(use_rife), "use_esrgan": bool(use_esrgan),
            "use_cugan": bool(use_cugan), "cugan_denoise": s.cugan_denoise,
            "scale_factor": scale_factor,
        }
        src_entries: dict[str, dict] = {}
        enc_entries: dict[str, dict] = {}
        src_complete = False

        def save_manifest() -> None:
            data = {**manifest_expected, "src_complete": src_complete,
                    "src_chunks": src_entries, "enc_chunks": enc_entries}
            tmp_manifest = job_dir / "manifest.json.tmp"
            try:
                tmp_manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")
                tmp_manifest.replace(manifest_path)
            except OSError:
                pass

        def entry_ok(path: Path, entry: object, min_size: int) -> bool:
            if not isinstance(entry, dict) or not path.is_file():
                return False
            try:
                size = path.stat().st_size
            except OSError:
                return False
            return (size > min_size and size == entry.get("size")
                    and _sha256_file(path) == entry.get("sha256"))

        def clear_chunks() -> None:
            for d in (src_chunks_dir, enc_chunks_dir):
                for f in d.glob("*.mkv"):
                    f.unlink(missing_ok=True)

        self._resume_dir = job_dir
        try:
            manifest: dict = {}
            if manifest_path.is_file():
                try:
                    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        manifest = loaded
                except (OSError, json.JSONDecodeError):
                    manifest = {}
            manifest_match = all(manifest.get(k) == v for k, v in manifest_expected.items())
            existing = list(src_chunks_dir.glob("chunk_*.mkv")) + list(enc_chunks_dir.glob("out_*.mkv"))
            if manifest_match:
                src_entries = manifest.get("src_chunks") or {}
                enc_entries = manifest.get("enc_chunks") or {}
                src_complete = bool(manifest.get("src_complete"))
                if src_complete:
                    on_disk = sorted(p.name for p in src_chunks_dir.glob("chunk_*.mkv"))
                    # src chunks: hash is the guard; last segment may be
                    # tiny, so only require non-empty here.
                    if on_disk != sorted(src_entries) or not all(
                        entry_ok(src_chunks_dir / name, src_entries[name], 0) for name in on_disk
                    ):
                        self.log_msg.emit("  [Resume] Source chunks failed manifest validation — re-splitting")
                        clear_chunks()
                        src_entries, enc_entries, src_complete = {}, {}, False
                elif existing:
                    self.log_msg.emit("  [Resume] Incomplete split found (no complete manifest) — discarding partial chunks")
                    clear_chunks()
                    src_entries, enc_entries = {}, {}
            elif existing:
                self.log_msg.emit("  [Resume] Existing chunks do not match current settings/source — discarding")
                clear_chunks()
            save_manifest()

            chunk_list = sorted(src_chunks_dir.glob("chunk_*.mkv")) if src_complete else []
            if not chunk_list:
                self.progress.emit(4, self._tr("msg_chunk_split"))
                split_cmd = [
                    str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(info.path), "-map", "0:V:0", "-c:v", "copy",
                    "-f", "segment", "-segment_time", str(max(8, eff_chunk_sec)), "-reset_timestamps", "1",
                    str(src_chunks_dir / "chunk_%05d.mkv"),
                ]
                if self._run_monitored(split_cmd) != 0:
                    return False, "Chunk split failed"
                chunk_list = sorted(src_chunks_dir.glob("chunk_*.mkv"))
                if chunk_list:
                    src_entries = {
                        p.name: {"size": p.stat().st_size, "sha256": _sha256_file(p)}
                        for p in chunk_list
                    }
                    src_complete = True
                    save_manifest()
            if not chunk_list:
                return False, "No video chunks generated"

            t_start = time.monotonic()
            completed_mkvs: list[Path] = []
            n_chunks = len(chunk_list)

            for ci, c_path in enumerate(chunk_list):
                if self._cancel.is_set():
                    return False, "Canceled"
                out_chunk = enc_chunks_dir / f"out_{ci:05d}.mkv"
                if entry_ok(out_chunk, enc_entries.get(out_chunk.name), 1024):
                    completed_mkvs.append(out_chunk)
                    continue
                if out_chunk.is_file():
                    self.log_msg.emit(f"  [Resume] Chunk {ci + 1} not manifest-validated — re-encoding")
                    out_chunk.unlink(missing_ok=True)

                c_info = probe_media(c_path, ep.ffprobe)
                c_dur = max(0.05, c_info.duration if c_info.duration > 0 else (max(1.0, info.duration) / n_chunks))

                def rep(stage_key: str, sf: float) -> None:
                    ov = 5.0 + ((ci + sf) / n_chunks) * 90.0
                    eta = ((time.monotonic() - t_start) * (100.0 - ov) / max(1.0, ov - 5.0)) if ov > 6.0 else 0.0
                    self.progress.emit(
                        int(ov),
                        self._tr("msg_chunk_progress").format(idx=idx + 1, total=total, c=ci + 1, ct=n_chunks, stage=self._tr(stage_key), pct=int(ov), eta=fmt_duration(eta)),
                    )

                for d in (f_in, f_rife, f_up):
                    shutil.rmtree(d, ignore_errors=True)
                    d.mkdir(parents=True, exist_ok=True)

                rep("stage_extract", 0.02)
                fps_flag = ["-fps_mode", "passthrough"] if ep.ffmpeg_has_fps_mode else ["-vsync", "0"]
                if self._run_monitored([str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error", "-i", str(c_path), "-map", "0:v:0", *fps_flag, "-start_number", "1", str(f_in / "%08d.png")]) != 0:
                    return False, f"Extract failed on chunk {ci + 1}"
                n_in = sum(1 for _ in f_in.glob("*.png"))
                if n_in == 0:
                    continue

                cur_dir, cur_count = f_in, n_in
                chunk_fps = max(1.0, n_in / c_dur) if c_info.duration > 0 else info.fps

                if use_rife and ep.rife and n_in >= 2:
                    # -n is a frame count, not an fps: derive it from the
                    # chunk's real duration x target fps (chunk_fps may
                    # differ from info.fps on VFR / segment boundaries).
                    n_out = max(cur_count, int(round(c_dur * out_fps)))
                    m_name = eff_rife_model
                    # Only RIFE v4 models accept a custom -n count; older
                    # models (rife-anime etc.) error out if it is passed.
                    can_custom_n = ep.rife_supports_n and (not m_name or "v4" in m_name.lower())
                    if ci == 0 and not can_custom_n:
                        self.log_msg.emit(
                            f"  [RIFE] Custom frame count unavailable (supports_n={ep.rife_supports_n}, model={m_name or 'default'}); "
                            f"default 2x output will be retimed to preserve duration (target {out_fps:.3f} fps may not be hit)"
                        )
                    rife_attempts = [route.ncnn_threads]
                    if route.ncnn_threads != "1:1:1":
                        rife_attempts.append("1:1:1")
                    rife_ok = False
                    for att_idx, thr in enumerate(rife_attempts):
                        if att_idx > 0:
                            shutil.rmtree(f_rife, ignore_errors=True)
                            f_rife.mkdir(parents=True, exist_ok=True)
                            self.log_msg.emit(f"  [RIFE Retry] Chunk {ci + 1} failed with -j {rife_attempts[0]} — retrying safely with -j {thr}...")
                        rife_cmd = [str(ep.rife), "-i", str(cur_dir), "-o", str(f_rife), "-g", str(route.gpu_index), "-j", thr, "-f", "%08d.png"]
                        if m_name:
                            rife_cmd += ["-m", m_name]
                        if can_custom_n:
                            rife_cmd += ["-n", str(n_out)]
                        if ep.rife_supports_u and route.use_rife_uhd:
                            rife_cmd += ["-u"]
                        rc_rife = self._run_monitored(
                            rife_cmd,
                            cwd=ep.rife.parent,
                            out_dir=f_rife,
                            expected_files=n_out,
                            on_frac=lambda fr: rep("stage_rife", 0.08 + fr * 0.40),
                            log_head_lines=(ci == 0 and att_idx == 0),
                        )
                        if self._cancel.is_set():
                            return False, "Canceled"
                        if rc_rife == 0 and any(f_rife.glob("*.png")):
                            rife_ok = True
                            break
                    if not rife_ok:
                        return False, f"RIFE failed on chunk {ci + 1}"
                    cur_dir = f_rife
                    cur_count = sum(1 for _ in f_rife.glob("*.png"))
                    # Encode at the fps the frames actually represent so
                    # duration/audio sync survive a default-2x RIFE run;
                    # with -n honoured this equals out_fps.
                    chunk_fps = out_fps
                    if ci == 0 and abs(chunk_fps - out_fps) > 0.5:
                        self.log_msg.emit(
                            f"  [RIFE] Chunk {ci + 1}: {n_in}->{cur_count} frames = {chunk_fps:.3f} fps "
                            f"(target {out_fps:.3f}); encoding at actual fps to preserve duration"
                        )
                    shutil.rmtree(f_in, ignore_errors=True)

                if (use_esrgan and ep.realesrgan) or (use_cugan and ep.realcugan):
                    up_attempts = [(route.ncnn_threads, route.tile_size)]
                    safe_tile = 200 if (route.tile_size == 0 or route.tile_size > 200) else route.tile_size
                    if route.ncnn_threads != "1:1:1" or safe_tile != route.tile_size:
                        up_attempts.append(("1:1:1", safe_tile))
                    up_ok = False
                    for att_idx, (thr, t_sz) in enumerate(up_attempts):
                        if att_idx > 0:
                            shutil.rmtree(f_up, ignore_errors=True)
                            f_up.mkdir(parents=True, exist_ok=True)
                            self.log_msg.emit(f"  [AI Upscale Retry] Chunk {ci + 1} failed — retrying safely with -j {thr} -t {t_sz}...")
                        if use_esrgan and ep.realesrgan:
                            if s.content_type == "live":
                                m_name = "realesrgan-x4plus"
                                if ep.realesrgan_models and m_name not in ep.realesrgan_models:
                                    picks = [m for m in ep.realesrgan_models if "anime" not in m.lower()]
                                    m_name = picks[0] if picks else ep.realesrgan_models[0]
                            else:
                                m_name = "realesr-animevideov3"
                                if ep.realesrgan_models and m_name not in ep.realesrgan_models:
                                    picks = [m for m in ep.realesrgan_models if "anime" in m.lower()]
                                    m_name = picks[0] if picks else ep.realesrgan_models[0]
                            eff_s = 4 if "x4" in m_name.lower() else max(2, min(4, scale_factor))
                            up_cmd = [str(ep.realesrgan), "-i", str(cur_dir), "-o", str(f_up), "-n", m_name, "-s", str(eff_s), "-t", str(t_sz), "-g", str(route.gpu_index), "-j", thr, "-f", "png"]
                            up_cwd = ep.realesrgan.parent
                        else:
                            assert ep.realcugan is not None
                            m_dir = "models-se" if (not ep.realcugan_models or "models-se" in ep.realcugan_models) else ep.realcugan_models[0]
                            eff_s = max(2, min(3 if "pro" in m_dir else 4, scale_factor))
                            up_cmd = [str(ep.realcugan), "-i", str(cur_dir), "-o", str(f_up), "-m", m_dir, "-s", str(eff_s), "-n", str(s.cugan_denoise), "-t", str(t_sz), "-g", str(route.gpu_index), "-j", thr, "-f", "png"]
                            up_cwd = ep.realcugan.parent
                        rc_up = self._run_monitored(
                            up_cmd,
                            cwd=up_cwd,
                            out_dir=f_up,
                            expected_files=cur_count,
                            on_frac=lambda fr: rep("stage_upscale", 0.50 + fr * 0.35),
                            log_head_lines=(ci == 0 and not use_rife and att_idx == 0),
                        )
                        if self._cancel.is_set():
                            return False, "Canceled"
                        if rc_up == 0 and any(f_up.glob("*.png")):
                            up_ok = True
                            break
                    if not up_ok:
                        return False, f"AI upscale failed on chunk {ci + 1}"
                    shutil.rmtree(cur_dir, ignore_errors=True)
                    cur_dir = f_up

                rep("stage_encode", 0.88)
                rc_enc = self._encode_chunk(out_chunk, chunk_fps, out_w, out_h, plan, use_nvencc_vsr, frames_dir=cur_dir, frame_size=(info.width,info.height))
                for d in (f_in, f_rife, f_up):
                    shutil.rmtree(d, ignore_errors=True)
                if rc_enc != 0 or not out_chunk.is_file() or out_chunk.stat().st_size <= 1024:
                    return False, f"Encode failed on chunk {ci + 1}"
                enc_entries[out_chunk.name] = {
                    "size": out_chunk.stat().st_size,
                    "sha256": _sha256_file(out_chunk),
                }
                save_manifest()
                completed_mkvs.append(out_chunk)

            self.progress.emit(96, self._tr("msg_muxing"))
            concat_file = job_dir / "concat.txt"
            concat_file.write_text("\n".join(f"file '{p.resolve().as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for p in completed_mkvs) + "\n", encoding="utf-8")
            mux_cmd = [str(ep.ffmpeg), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-i", str(info.path), "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy"]
            if s.container == "mkv":
                mux_cmd += ["-map", "1:s?", "-map", "1:t?", "-map_chapters", "1", "-c:a", "copy", "-c:s", "copy"]
            else:
                all_safe = all(ac in MP4_SAFE_AUDIO for ac in info.audio_codecs) if info.audio_codecs else True
                mux_cmd += ["-c:a", "copy" if all_safe else "aac"]
                if not all_safe:
                    mux_cmd += ["-b:a", "192k"]
                mux_cmd += ["-movflags", "+faststart"]
            mux_cmd += [str(out_path)]
            if self._run_monitored(mux_cmd) != 0 or not out_path.is_file():
                return False, "Final remux failed"

            return True, ""
        finally:
            for d in (f_in, f_rife, f_up):
                shutil.rmtree(d, ignore_errors=True)
            if not self.settings.keep_resume:
                shutil.rmtree(job_dir, ignore_errors=True)

    def _compare_encoders(self, info, width, height, fps, plan):
        """Rank FFmpeg encoders using the same two lossless reference excerpts."""
        s = self.settings
        if (plan.rate_mode != "vbr_wide" or info.duration < 120 or s.encoder_choice != "auto"
                or s.strategy not in {"auto", "quality_ai"} or s.gpu_id >= 0
                or plan.route.route_id == "bfrc_dshow" or plan.encoder in {"nvencc", "qsvenc", "vceenc"}):
            return plan
        hardware = [e for e in self.hw.working_encoders if e.endswith(("_nvenc", "_amf", "_qsv"))]
        pool = hardware or [e for e in self.hw.working_encoders if e.startswith("lib")]
        choices = []
        for enc in dict.fromkeys([plan.encoder] + pool):
            codec = {"libsvtav1": "av1", "libx265": "hevc", "libx264": "h264"}.get(enc, enc.split("_")[0])
            if s.codec not in {"auto", codec} or (codec == "h264" and s.codec == "auto" and plan.codec != codec):
                continue
            ten = s.use_10bit and enc in self.hw.tenbit_encoders and codec != "h264"
            uhq = enc in self.hw.uhq_encoders
            route = replace(plan.route, encoder=enc, codec=codec, use_10bit=ten, use_uhq=uhq,
                            reason_en=f"Sample comparison → {enc}", reason_ko=f"샘플 비교 → {enc}")
            choices.append(replace(plan, encoder=enc, codec=codec, use_10bit=ten, use_uhq=uhq, route=route))
        if len(choices) < 2:
            return plan
        ep = self.hw.engines
        base = [str(ep.ffmpeg), "-nostdin", "-y", "-v", "error"]
        vf = build_full_vf(width, height, s, ep)
        # Match output bits per frame. Avoid rerunning expensive AI during screening.
        rate = max(16, round(plan.video_kbps * info.fps / fps))
        self.log_msg.emit(f"  [Compare] {len(choices)} encoders | {rate} kb/s at source fps")
        with tempfile.TemporaryDirectory(dir=resolve_work_root(s.work_dir), prefix="compare-") as tmp:
            root = Path(tmp)
            ref = root / "ref.mkv"
            cmd = base.copy()
            for pos in (0.23, 0.71):
                cmd += ["-ss", f"{pos*info.duration:.4f}", "-t", "1", "-i", str(info.path)]
            cmd += ["-filter_complex", f"[0:V:0][1:V:0]concat=n=2:v=1:a=0,{vf}[v]",
                    "-map", "[v]", "-c:v", "ffv1", str(ref)]
            if self._run_monitored(cmd):
                return plan
            best_score, best = -math.inf, plan
            for candidate in choices:
                if self._cancel.is_set():
                    break
                clip = root / "trial.mkv"
                args = build_ff_encoder_args(replace(candidate, video_kbps=rate), s.content_type, True)
                start = time.monotonic()
                if self._run_monitored(base + ["-i", str(ref), *args, str(clip)]):
                    continue
                elapsed = time.monotonic() - start
                size = self._video_bytes(clip)
                if not size:
                    continue
                stats = root / "ssim.txt"
                stats.unlink(missing_ok=True)
                cmd = base + ["-i", str(clip), "-i", str(ref), "-filter_complex",
                              "[0:v][1:v]ssim=stats_file=ssim.txt", "-f", "null", "-"]
                if self._run_monitored(cmd, cwd=root) or not stats.exists():
                    continue
                values = re.findall(r"All:([0-9.]+)", stats.read_text(encoding="ascii"))
                if not values:
                    continue
                similarity = sum(map(float, values)) / len(values)
                ratio = size * 8 / (rate * 2000)
                # Penalize extra bits and, in balanced mode, slower trial runs.
                score = -10 * math.log10(max(1e-6, 1 - similarity)) - 4 * math.log2(max(1, ratio))
                if s.strategy == "auto":
                    score -= 0.6 * math.log2(max(0.05, elapsed))
                self.log_msg.emit(f"  [Compare] {candidate.encoder} SSIM={similarity:.5f} "
                                  f"time={elapsed:.2f}s size={ratio:.1%} score={score:.2f}")
                if score > best_score:
                    best_score, best = score, candidate
            self.log_msg.emit(f"  [Compare] Selected {best.encoder}")
            return best

    def _race_routes(self, info, w, h, fps, plan, scene):
        """Trial real pipelines on one common excerpt, without publishing trial status."""
        s, ep = self.settings, self.hw.engines
        if (s.temporal or s.strategy != "auto" or s.size_mode != "target" or info.duration < 12
                or s.pipeline_mode != "auto" or self._cancel.is_set()):
            return plan
        variants = [plan]
        # Compare native frame generation/BFRC with RIFE where supported.
        if fps >= info.fps * 1.99999 or plan.route.route_id == 'bfrc_dshow':
            vs = build_encode_plan(info, replace(s, pipeline_mode="vspipe"), self.hw)
            if vs.route.route_id == "vspipe_pipe":
                variants.append(vs)
            if s.encoder_choice == "auto" and s.upscaler == "auto":
                native = build_encode_plan(info, replace(s, pipeline_mode="zero_disk", strategy="fast_hw"), self.hw)
                if native.route.route_id.endswith("_zero_disk"):
                    variants.append(native)
        if s.upscaler == "auto" and w > info.width and s.content_type == "anime":
            for base in variants.copy():
                r = base.route
                if r.route_id == "vspipe_pipe":
                    for up in ("lanczos", "realesrgan", "realcugan"):
                        if up == "lanczos" or up in ep.vs_upscalers:
                            variants.append(replace(base, route=replace(r, upscale_backend=up)))
                elif r.route_id == "ncnn_chunked" and r.upscale_backend in ("realesrgan", "realcugan"):
                    variants.append(replace(base, route=replace(r, upscale_backend="lanczos")))
        if plan.route.route_id == "bfrc_dshow":
            if (s.encoder_choice in {"auto", "vceenc"} and "vceenc" in self.hw.working_encoders
                    and ep.vceenc_has_frc and plan.codec in ep.vceenc_codecs
                    and (not plan.use_10bit or ep.vceenc_has_10bit)):
                variants.append(replace(plan, encoder="vceenc", route=replace(
                    plan.route, route_id="vceenc_zero_disk", encoder="vceenc", interp_backend="vce_frc")))
            if ep.rife and not any(r.route.route_id == "vspipe_pipe" for r in variants):
                variants.append(replace(plan, route=replace(plan.route, route_id="ncnn_chunked",
                                                            interp_backend="rife_ncnn")))
        unique = {}
        for v in variants:
            r = v.route
            unique.setdefault((r.route_id, r.interp_backend, r.upscale_backend, v.encoder), v)
        if len(unique)<2 and plan.route.route_id != "bfrc_dshow":
            return plan
        log = self.log_msg.emit
        pending = list(unique.values())
        # Avoid expensive driver initialization for low-priority alternatives on short jobs.
        if info.duration < 180 and plan.route.route_id == "vspipe_pipe" and s.content_type=="anime":
            pending.sort(key=lambda v: {"lanczos":0,"realesrgan":1,"realcugan":2}.get(v.route.upscale_backend,3)
                         if v.route.route_id=="vspipe_pipe" else 4)
            pending = pending[:2]
        if len(pending)<2 and plan.route.route_id!="bfrc_dshow":
            return plan
        stat = info.path.stat()
        engine_stamp = [(str(p), p.stat().st_mtime_ns) for p in
                        (ep.ffmpeg,ep.vspipe,ep.nvencc,ep.vceenc,ep.qsvenc,ep.rife,ep.bfrc_dll) if p and p.is_file()]
        key = (str(info.path.resolve()),stat.st_size,stat.st_mtime_ns,compute_hw_fingerprint(self.hw),
               engine_stamp,repr(s),w,h,fps,repr(pending),VS_RIFE_VERSION,APP_VERSION_FULL,"holdout4")
        digest = hashlib.sha256(repr(key).encode()).hexdigest()
        cache = APP_DIR/"quality-trials.json"
        try:
            data = json.loads(cache.read_text(encoding="utf8"))
            data = {k:v for k,v in data.items() if isinstance(v,list) and len(v)==2 and 0<=time.time()-v[0]<86400}
        except (OSError,ValueError,TypeError,AttributeError):
            data = {}
        if digest in data and type(data[digest][1]) is int and 0<=data[digest][1]<len(pending):
            cached = pending[data[digest][1]]
            log(f"  [Quality] Same file and settings, cached {cached.route.interp_backend}/{cached.route.upscale_backend}")
            return cached
        import celscale_quality as quality
        withheld = fps > info.fps + .5
        ratio = fps/info.fps
        scale = min(1., 1440/max(w,h))
        qw,qh = max(32,safe_even(w*scale)),max(32,safe_even(h*scale))
        fmt = f"scale={qw}:{qh}:flags=lanczos,format=gray"
        base = [str(ep.ffmpeg), "-nostdin","-v","error"]
        results = []
        with tempfile.TemporaryDirectory(prefix="race-",dir=resolve_work_root(s.work_dir),ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            src = root/"clip.mkv"
            ten = any(k in info.pix_fmt for k in ("10","12"))
            args = ["-c:v","ffv1"] if ten else ["-c:v","libx264","-preset","ultrafast","-crf","9"]
            step = 2 if withheld else 1
            # Keep the original cadence for BFRC. Only the reference receives odd frames.
            # A requested grade is intentional, not a reconstruction error.
            grade = [f for f in build_look_filters(s,ep) if f.startswith("eq=")]
            reference_fmt = ",".join(grade+[fmt])
            graph = (f"[0:V:0]trim=end_frame={step*8+1},split=2[r][t];[r]{reference_fmt}[ref];"
                     f"[t]select='not(mod(n,{step}))',setpts=N/({info.fps:.9f}*TB)[test]")
            ref_path = root/"source.gray"
            if self._run_monitored(base+["-ss",str(min(info.duration-1.5,scene.pos*info.duration)),
                    "-i",str(info.path),"-filter_complex",graph,"-map","[ref]","-fps_mode","passthrough",
                    "-f","rawvideo",str(ref_path),"-map","[test]","-r",f"{info.fps:.9f}",*args,str(src)]):
                return plan
            sample = probe_media(src,ep.ffprobe)
            ref = quality.frames(ref_path,qw,qh)
            if not sample.valid or len(ref)<step*8+1:
                return plan
            for j,candidate in enumerate(pending):
                if self._cancel.is_set():
                    return plan
                route = candidate.route
                label = f"{route.interp_backend}/{route.upscale_backend}/{candidate.encoder}"
                message = f"[Quality] {j+1}/{len(pending)} {label}"
                self.progress.emit(1,message)
                log("  "+message)
                trial_s = auto_look(s,scene,route.upscale_backend,candidate.video_kbps*1000/(w*h*fps))
                worker = ProcessingWorker([],replace(trial_s,work_dir=folder,keep_resume=False),self.hw,self.lang,{},"")
                worker._cancel,worker._active_procs,worker._proc_lock = self._cancel,self._active_procs,self._proc_lock
                diagnostics = []
                worker.log_msg.connect(diagnostics.append)
                dest = root/f"test{j}.{s.container}"
                try:
                    start = time.monotonic()
                    if route.route_id=="vspipe_pipe":
                        ok = worker._run_vspipe_ram_pipe(0,1,sample,w,h,fps,candidate,dest)
                    elif route.route_id.endswith("_zero_disk"):
                        ok = worker._run_rigaya_zero_disk_pass(0,1,sample,w,h,fps,candidate,dest)
                    elif route.route_id=="bfrc_dshow":
                        ok = worker._run_bfrc_dshow_pass(0,1,sample,w,h,fps,candidate,dest)
                        for msg in diagnostics:
                            if "[BFRC]" in msg:
                                log(msg)
                    else:
                        ok,_ = worker._encode_route(0,1,sample,w,h,fps,candidate,dest)
                    elapsed = time.monotonic()-start
                    result = probe_media(dest,ep.ffprobe) if ok else None
                    if (not result or not result.valid or abs(result.fps-fps)>.6 or
                        (result.width,result.height)!=(w,h) or abs(result.duration-sample.duration)>.14):
                        log(f"  [Quality] {label} failed trial or output validation")
                        continue
                    decoded = root/f"out{j}.gray"
                    if self._run_monitored(base+["-i",str(dest),"-map","0:V:0","-vf",fmt,"-frames:v",
                            str(math.ceil(9*ratio)),"-fps_mode","passthrough","-f","rawvideo",str(decoded)]):
                        continue
                    out = quality.frames(decoded,qw,qh)
                    metrics = quality.compare(ref,out,ratio,withheld)
                    if (route.route_id=="bfrc_dshow" and metrics.repeats is not None
                            and metrics.repeats>=.8 and len(pending)>1):
                        log("  [BFRC] Repeated moving frames in sample, checking other routes.")
                        continue
                    speed = sample.duration*fps/max(.001,elapsed)
                    results.append((j,candidate,metrics,speed,out[0].copy()))
                    del out
                except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as exc:
                    log(f"  [Quality] {label} skipped: {exc}")
            if not results or self._cancel.is_set():
                return plan
            texts = quality.ocr_scores(root,[ref[0]]+[row[4] for row in results]) if any(
                row[2].strokes is not None for row in results) else None
            ranked = []
            for i,(j,v,metrics,speed,_) in enumerate(results):
                if texts:
                    metrics = replace(metrics,ocr=texts[i])
                r = v.route
                score = .35*route_score(r,scene,w/info.width,speed,v.use_10bit)-metrics.penalty()
                log(f"  [Quality] {r.interp_backend}/{r.upscale_backend} {speed:.1f} fps {metrics.summary()} score={score:.3f}")
                ranked.append((score,j))
        _,winner = max(ranked,key=lambda row:row[0])
        best = pending[winner]
        if len(results)==len(pending) and plan.route.route_id!="bfrc_dshow":
            try:
                data[digest] = [time.time(),winner]
                staging = cache.with_suffix(f".{os.getpid()}.tmp")
                staging.write_text(json.dumps(dict(list(data.items())[-128:])),encoding="utf8")
                staging.replace(cache)
            except OSError:
                pass
        label = f"{best.route.interp_backend} + {best.route.upscale_backend}"
        log(f"  [Quality] Selected {label}")
        return replace(best,route=replace(best.route,reason_en="Measured quality: "+label,reason_ko="화질 실측 "+label))


    def _process_one(self, idx, total, info):
        saved = self.settings
        if saved.subtitle_remove:
            info = self._subtitle_preprocess(info, saved) or info
        try:
            scene = None
            if saved.auto_content or saved.auto_filters or (saved.strategy == "auto" and saved.size_mode == "target"):
                self.progress.emit(0, "영상 분석 중" if self.lang == "ko" else "Analyzing video")
                scene = analyze(self.hw.engines.ffmpeg, info.path, info.duration, self._cancel.is_set)
            if scene:
                self.log_msg.emit(f"  [Analysis] {scene.kind} flat={scene.flat:.1%} edges={scene.edges:.1%} "
                                  f"motion={scene.motion:.1%} grain={scene.grain:.1%}")
                if saved.auto_content:
                    self.settings = replace(saved, content_type=scene.kind)
                else:
                    scene = replace(scene, kind=saved.content_type)
            return self._process_analyzed(idx, total, info, scene)
        finally:
            self.settings = saved

    def _subtitle_preprocess(self, info, s):
        # Extract burned-in subtitles to SRT beside the source, inpaint
        # them out, and hand the cleaned file to the normal pipeline so
        # interpolation/upscale never sees the subtitle text.
        try:
            from celscale_subtitle import extract_segments, write_srt, remove_subtitles, ai_correct
            log = lambda t: self.log_msg.emit(t)
            app_dir = self.hw.engines.ffmpeg.parent.parent.parent if self.hw.engines.ffmpeg else None
            segments = extract_segments(info.path, s.subtitle_lang, app_dir, log,
                                        self._cancel.is_set)
            if not segments:
                return None
            vram = max((g.vram_mb / 1024 for g in self.hw.gpus), default=0.0)
            segments = ai_correct(segments, s.subtitle_lang, log, vram, s.subtitle_translate_to)
            srt = write_srt(segments, info.path.with_suffix(".srt"))
            log(f"[Subtitle] SRT written: {srt}")
            cleaned = info.path.with_name(info.path.stem + "_nosub.mp4")
            if remove_subtitles(info.path, segments, cleaned,
                                self.hw.engines.ffmpeg, log, srt, self._cancel.is_set,
                {"nvidia": "h264_nvenc", "intel": "h264_qsv", "amd": "h264_amf"}.get(
                    (self.hw.gpus[0].vendor if self.hw.gpus else ""), "libx264")):
                return replace(info, path=cleaned)
        except Exception as exc:
            self.log_msg.emit(f"[Subtitle] preprocess failed ({exc}); using original")
        return None

    def _process_analyzed(self, idx, total, info, scene):
        _job_t0 = time.monotonic()
        self.log_msg.emit(f"  [job] start {info.path.name} {info.width}x{info.height} {info.fps:.3f}fps dur={info.duration:.1f}s size={info.path.stat().st_size/1048576:.0f}MB")
        ep = self.hw.engines
        assert ep.ffmpeg and ep.ffprobe
        s = self.settings
        out_w, out_h = compute_output_dims(info.width, info.height, s)
        out_fps = compute_output_fps(info.fps, s)
        plan = build_encode_plan(info, s, self.hw)
        if s.temporal:
            if s.dpir:
                if not ep.vspipe or not (ep.vspipe.parent/"vs-plugins/models/dpir/drunet_deblocking_color.onnx").is_file():
                    return False, "DPIR model missing · vs-mlrt / models/dpir/drunet_deblocking_color.onnx"
                if s.pipeline_mode=="auto" and out_fps>=info.fps*1.99999:
                    candidate = build_encode_plan(info,replace(s,pipeline_mode="vspipe"),self.hw)
                    if candidate.route.route_id=="vspipe_pipe":
                        plan=candidate
                self.log_msg.emit("[Restore] DPIR / DRUNet deblocking color · 512×384 max · source grid mask before FPS conversion")
            if not ep.vspipe or not next(vs_providers(self.hw,plan.route.gpu_index,APP_DIR),None):
                return False, "AI 복원 엔진이 없습니다. VapourSynth와 RIFE를 설치하세요." if self.lang=="ko" else "Temporal restoration requires VapourSynth and RIFE."
            if plan.route.route_id in ("bfrc_dshow","ncnn_chunked"):
                if s.pipeline_mode=="auto":
                    plan = build_encode_plan(info,replace(s,pipeline_mode="vspipe"),self.hw)
                if plan.route.route_id in ("bfrc_dshow","ncnn_chunked"):
                    return False, "AI 복원은 VapourSynth 또는 직접 인코딩 경로가 필요합니다." if self.lang=="ko" else "Temporal restoration needs VapourSynth or a direct encode route."
        try:
            if scene:
                plan = self._race_routes(info, out_w, out_h, out_fps, plan, scene)
                s = self.settings = auto_look(s, scene, plan.route.upscale_backend,
                                              plan.video_kbps*1000/(out_w*out_h*out_fps))
            if (scene and s.strategy == "auto" and plan.rate_mode == "vbr_wide"
                    and scene.kind == "anime" and scene.flat > .80 and scene.motion < .05):
                # Very sparse animation tends to undershoot VBR. Leave headroom below 140%.
                plan = replace(plan, video_kbps=round(plan.video_kbps * 1.16))
                self.log_msg.emit("  [Size] Low-motion animation: +16% VBR headroom")
            plan = self._compare_encoders(info, out_w, out_h, out_fps, plan)
        except (OSError,ValueError,ImportError) as exc:
            self.log_msg.emit(f"  [Compare] Using original plan: {exc}")
        if self._cancel.is_set():
            return False, "Canceled"
        route = plan.route

        if s.size_mode == "target" and info.duration <= 0:
            return False, "Target size requires known duration"
        if plan.rate_mode in {"cq_search", "vmaf_search"}:
            cached = self.cal_cache.get(str(info.path.resolve()))
            if cached and not s.auto_content and cached.settings_sig == self.cal_sig:
                plan.cq_value = cached.cq
                self.log_msg.emit(f"  Using pre-calibrated unconstrained CQ {cached.cq} (Est. {fmt_size_mb(cached.est_total_mb)})")
            else:
                res = run_autonomous_cq_search(
                    info, s, self.hw, plan,
                    cancel_evt=self._cancel,
                    on_step=lambda st: self.progress.emit(3, self._tr("msg_searching_cq").format(idx=idx + 1, total=total, step=st)),
                    log_cb=lambda ln: self.log_msg.emit(ln),
                )
                if self._cancel.is_set():
                    return False, "Canceled"
                if not res and plan.rate_mode == "cq_search":
                    plan.rate_mode = "vbr_wide"
                if res:
                    plan.cq_value = res.cq
                    v_note = f", VMAF {res.vmaf_score:.2f}" if res.vmaf_score else ""
                    self.log_msg.emit(f"  Selected unconstrained CQ {res.cq} -> projected {fmt_size_mb(res.est_total_mb)}{v_note}")

        look_desc = ",".join(build_look_filters(s, ep, scope="encode")) or "none"
        if s.temporal:
            look_desc = "temporal_rife" if look_desc=="none" else look_desc+" + temporal_rife"
        if s.mosaic:
            look_desc = "mosaic_auto" if look_desc == "none" else look_desc + " + mosaic_auto"
        self.log_msg.emit(
            f"=== [{idx + 1}/{total}] {info.path.name} ===\n"
            f"  Auto Route: {route.route_id} ({route.reason_en})\n"
            f"  {info.width}x{info.height} @{info.fps:.3f} -> {out_w}x{out_h} @{out_fps:.3f} | "
            f"Interp={route.interp_backend} | Up={route.upscale_backend} | ComputeGPU[{route.gpu_index}] EncGPU[{route.encode_gpu_index}] Tile={route.tile_size}\n"
            f"  Codec={plan.codec.upper()} 10bit={plan.use_10bit} Enc={plan.encoder} UHQ={plan.use_uhq} "
            f"Preset={route.encoder_preset} | Mode={plan.rate_mode} (CQ={plan.cq_value}) | Look={look_desc}"
        )

        ok, note = self._save_checked(idx, total, info, out_w, out_h, out_fps, plan)
        elapsed = max(0.001, time.monotonic() - _job_t0)
        if ok:
            speed = info.duration / elapsed
            self.log_msg.emit(f"  [Total] {elapsed:.2f}s | {speed:.2f}x realtime | "
                              f"~{speed*out_fps:.1f} output fps incl. setup and mux")
        return ok, note

    def _video_bytes(self, path):
        """Count compressed packets without decoding or buffering a movie in RAM."""
        cmd = [str(self.hw.engines.ffprobe), "-v", "error", "-select_streams", "V:0",
               "-show_entries", "packet=size", "-of", "csv=p=0", str(path)]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW) as proc:
            self._reg(proc)
            try:
                total = 0
                for line in proc.stdout:
                    if self._cancel.is_set():
                        proc.terminate()
                        return 0
                    size = line.partition(b",")[0].strip()
                    if size.isdigit():
                        total += int(size)
                return total if proc.wait() == 0 else 0
            finally:
                self._unreg(proc)

    def _fallback_plans(self, plan):
        # Retain the codec so file names, colour depth and explicit choices stay valid.
        if self.settings.encoder_choice != "auto":
            if plan.route.route_id != "direct_pass" and plan.encoder not in {"nvencc", "vceenc", "qsvenc"}:
                yield replace(plan, route=replace(plan.route, route_id="direct_pass"))
            return
        software = {"hevc": "libx265", "h264": "libx264", "av1": "libsvtav1"}[plan.codec]
        for enc in [plan.codec + suffix for suffix in ("_nvenc", "_qsv", "_amf")] + [software]:
            if enc not in self.hw.working_encoders:
                continue
            if enc == plan.encoder and plan.route.route_id == "direct_pass":
                continue
            yield replace(plan, encoder=enc, use_uhq=False,
                          use_10bit=plan.use_10bit and enc in self.hw.tenbit_encoders,
                          route=replace(plan.route, route_id="direct_pass", encoder=enc,
                                        interp_backend="cpu", upscale_backend="lanczos"))

    def _fit_output(self, idx, total, info, width, height, fps, plan, folder, suffix):
        targeted = plan.rate_mode in {"vbr_wide", "cq_search"}
        target = plan.target_mb * 1048576 if targeted else 0
        floor, aim, limit = math.ceil(target * SIZE_LOW), int(target * SIZE_AIM), int(target * SIZE_HIGH)
        if targeted and (limit <= 0 or info.duration <= 0):
            return None, "Invalid target size or duration"
        attempts = 2 if targeted else 1
        best, best_size, best_engine = None, 0, None
        error = "No valid output"
        for attempt in range(attempts):
            if self._cancel.is_set():
                return None, "Canceled"
            path = folder / (f"video-{attempt}" + suffix)
            if targeted:
                self.log_msg.emit(f"  [Size {attempt+1}/{attempts}] {plan.encoder} "
                                  f"{plan.rate_mode} {plan.video_kbps} kb/s | range {floor:,}–{limit:,} B")
            for candidate in (plan, *self._fallback_plans(plan)):
                if self._cancel.is_set():
                    return None, "Canceled"
                if candidate is not plan:
                    self.log_msg.emit(f"  [Fallback] FFmpeg + {candidate.encoder} | {error}")
                path.unlink(missing_ok=True)
                ok, error = self._encode_route(idx, total, info, width, height, fps, candidate, path)
                if self._cancel.is_set():
                    return None, "Canceled"
                if not ok:
                    continue
                result = probe_media(path, self.hw.engines.ffprobe)
                if not result.valid:
                    error = "No readable video stream"
                elif (result.width, result.height) != (width, height):
                    error = f"Unexpected resolution {result.width}x{result.height}"
                elif len(result.audio_codecs) < len(info.audio_codecs):
                    error = "Missing audio track(s)"
                elif info.duration > 0 and result.duration < info.duration - max(0.5, info.duration * 0.01):
                    error = f"Short output ({result.duration:.2f}s of {info.duration:.2f}s)"
                elif (info.video_duration and result.video_duration
                      and result.video_duration < info.video_duration - max(0.25, 3 / max(1, info.fps))):
                    error = f"Short video stream ({result.video_duration:.2f}s of {info.video_duration:.2f}s)"
                elif fps > info.fps + 0.5 and abs(result.fps - fps) > max(0.25, fps * 0.005):
                    error = f"Unexpected FPS {result.fps:.3f}, expected {fps:.3f}"
                else:
                    plan = candidate
                    break
                self.log_msg.emit(f"[Validation] {error}")
            else:
                break
            if not targeted:
                return path, ""
            actual = result.file_size_bytes
            self.log_msg.emit(f"  [Size] {actual:,} B ({actual / target:.2%})")
            if best_size < actual <= limit:
                if best:
                    best.unlink()
                best, best_size, best_engine = path, actual, self._active_engine
            if (self.settings.strategy == "auto" and floor > best_size >= target*.78
                    and attempt == 0):
                self.log_msg.emit("  [Size] Within 2 percentage points of the lower bound, skipping a full retry.")
                return best, ""
            if best_size >= floor or attempt + 1 == attempts:
                break
            video = self._video_bytes(path)
            if not 0 < video <= actual:
                error = "Unable to measure video packet sizes"
                break
            fixed = actual - video
            available = max(aim - fixed, (limit - fixed) // 2)
            if available <= 0:
                error = f"Audio, metadata and container require {fixed:,} bytes. Increase target."
                break
            # CQ has no requested bitrate. Start VBR from the observed non-video cost.
            nominal = available * 0.993 * 8 / (1000 * info.duration)
            rate = nominal if plan.rate_mode == "cq_search" else plan.video_kbps * available * 0.993 / video
            rate = max(16, int(min(rate, nominal * 2)))
            if plan.rate_mode == "vbr_wide" and rate == plan.video_kbps:
                break
            if path != best:
                path.unlink()
            if self._resume_dir:
                shutil.rmtree(self._resume_dir, ignore_errors=True)
                self._resume_dir = None
            plan = replace(plan, rate_mode="vbr_wide", video_kbps=rate)
        if self._cancel.is_set():
            return None, "Canceled"
        if best:
            if best_size < floor:
                self.log_msg.emit("  [Size] Below range after correction. Keeping the larger valid file.")
            self.log_msg.emit(f"  [Size] Selected {best_size:,} / {int(target):,} B ({best_size/target:.2%})")
            if best_engine and best_engine != self._active_engine:
                self._active_engine = best_engine
                self.engine_changed.emit(self.current_running_uid() or "", best_engine)
            return best, ""
        return None, error or f"No output within {limit:,} bytes. Increase target or reduce resolution/FPS."

    def _save_checked(self, idx, total, info, out_w, out_h, out_fps, plan):
        destination = self._build_output_path(info.path, plan)
        self._resume_dir = None
        # Stay on the destination filesystem and preserve the muxer extension.
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".cs-",
                                         ignore_cleanup_errors=True) as folder:
            staged, note = self._fit_output(idx, total, info, out_w, out_h, out_fps, plan,
                                            Path(folder), destination.suffix)
            if staged is None:
                return False, note
            result_size = staged.stat().st_size
            while True:
                if self._cancel.is_set():
                    return False, "Canceled"
                try:
                    # Both operations fail if another job claimed this name.
                    if os.name == "nt":
                        staged.rename(destination)
                    else:
                        os.link(staged, destination)
                    break
                except FileExistsError:
                    destination = self._build_output_path(info.path, plan)
            if self._resume_dir:
                shutil.rmtree(self._resume_dir, ignore_errors=True)
            size = fmt_size_mb(result_size / 1048576)
            if self._active_engine:
                self.log_msg.emit(f"  [Final pipeline] {self._active_engine.summary()}")
            self.log_msg.emit(f"  -> Saved: {destination} ({size})")
            return True, f"Saved: {destination.name} ({size})"

    def _encode_route(self, idx, total, info, out_w, out_h, out_fps, plan, out_path):
        route = plan.route
        ep = self.hw.engines

        if route.route_id == "direct_pass":
            return self._run_direct_pass(idx, total, info, out_w, out_h, out_fps, plan, out_path)

        if route.route_id == "bfrc_dshow":
            if self._run_bfrc_dshow_pass(idx, total, info, out_w, out_h, out_fps, plan, out_path):
                return True, ""
            if self._cancel.is_set():
                return False, "Canceled"
            self.log_msg.emit("  [Auto Fallback] BFRC DirectShow pass failed — falling back to VCEEncC / Vulkan AI...")
            if (self.settings.encoder_choice in {"auto", "vceenc"}
                    and "vceenc" in self.hw.working_encoders and ep.vceenc_has_frc
                    and plan.codec in ep.vceenc_codecs
                    and (not plan.use_10bit or ep.vceenc_has_10bit)):
                # Zero-disk with the BFRC route would not interpolate at
                # all (interp_backend=bfrc_afm has no rigaya branch);
                # retarget it to VCE hardware FRC so fps really rises.
                fb_plan = replace(plan, encoder="vceenc", route=replace(route, encoder="vceenc", interp_backend="vce_frc"))
                self.log_msg.emit(f"  [Auto Fallback] VCEEncC FRC interpolation {info.fps:.3f}->{out_fps:.3f} fps")
                if self._run_rigaya_zero_disk_pass(idx, total, info, out_w, out_h, out_fps, fb_plan, out_path):
                    return True, ""
                if self._cancel.is_set():
                    return False, "Canceled"
            else:
                self.log_msg.emit("  [Auto Fallback] No interpolating zero-disk fallback (needs vceenc+FRC) — chunk RIFE")
            return self._run_ncnn_chunked(idx, total, info, out_w, out_h, out_fps, plan, out_path)

        if route.route_id in {"nvencc_zero_disk", "qsvenc_zero_disk", "vceenc_zero_disk"}:
            # RIFE-OV input is 8-bit YUV420 only (rigaya docs); a 10-bit
            # source would lose gradation, so route it to chunk RIFE.
            if route.interp_backend.endswith("_rife_ov") and any(
                t in (info.pix_fmt or "") for t in ("10le", "10be", "12le", "12be", "p010", "p012")
            ):
                if ep.vspipe and ep.vsmlrt_backends:
                    self.log_msg.emit(f"  [Auto Route] 10-bit source ({info.pix_fmt}) — vs-mlrt TensorRT RIFE (float RGB, gradation preserved)")
                    if self._run_vspipe_ram_pipe(idx, total, info, out_w, out_h, out_fps, plan, out_path):
                        return True, ""
                    self.log_msg.emit("  [Auto Fallback] vs-mlrt pipe failed — chunk RIFE")
                else:
                    self.log_msg.emit(f"  [Auto Route] 10-bit source ({info.pix_fmt}) — RIFE-OV is 8-bit only, using chunk RIFE to preserve gradation")
                return self._run_ncnn_chunked(idx, total, info, out_w, out_h, out_fps, plan, out_path)
            if self._run_rigaya_zero_disk_pass(idx, total, info, out_w, out_h, out_fps, plan, out_path):
                return True, ""
            if self._cancel.is_set():
                return False, "Canceled"
            self.log_msg.emit("  [Auto Fallback] Zero-Disk GPU pass failed — falling back safely to VapourSynth / Vulkan AI...")
            if ep.vspipe and ep.vsmlrt_backends and out_fps > info.fps + 0.5:
                if self._run_vspipe_ram_pipe(idx, total, info, out_w, out_h, out_fps, plan, out_path):
                    return True, ""
            return self._run_ncnn_chunked(idx, total, info, out_w, out_h, out_fps, plan, out_path)

        if route.route_id == "vspipe_pipe":
            if self._run_vspipe_ram_pipe(idx, total, info, out_w, out_h, out_fps, plan, out_path):
                return True, ""
            if (not self._cancel.is_set() and route.upscale_backend in ep.vs_upscalers
                    and self.settings.upscaler == "auto"):
                self.log_msg.emit("  [Fallback] Retrying RIFE with Lanczos in RAM")
                simple = replace(plan, route=replace(route, upscale_backend="lanczos"))
                if self._run_vspipe_ram_pipe(idx, total, info, out_w, out_h, out_fps, simple, out_path):
                    return True, ""
            if self._cancel.is_set():
                return False, "Canceled"
            self.log_msg.emit("  [Auto Fallback] vspipe RAM pipe failed — falling back to Vulkan AI chunked path...")
            return self._run_ncnn_chunked(idx, total, info, out_w, out_h, out_fps, plan, out_path)

        return self._run_ncnn_chunked(idx, total, info, out_w, out_h, out_fps, plan, out_path)

    def run(self) -> None:
        ok = fail = 0
        while True:
            with self._queue_lock:
                if self._cancel.is_set():
                    remaining = list(self._pending)
                    self._pending.clear()
                    self._current_uid = None
                    for rem_uid, _ in remaining:
                        self.item_status.emit(rem_uid, "canceled", "Canceled")
                    break
                if not self._pending:
                    self._current_uid = None
                    break
                uid, item = self._pending.pop(0)
                self._current_uid = uid
                idx = self._completed_count
                total = self._completed_count + 1 + len(self._pending)

            self._active_engine = None
            self.item_status.emit(uid, "running", "Processing...")
            try:
                success, note = self._process_one(idx, total, item)
            except Exception as exc:
                success, note = False, str(exc)
                self.log_msg.emit(f"[EXCEPTION] {item.path.name}: {exc}")

            with self._queue_lock:
                self._current_uid = None
                self._completed_count += 1

            if not success and self._cancel.is_set():
                self.item_status.emit(uid, "canceled", "Canceled")
                with self._queue_lock:
                    remaining = list(self._pending)
                    self._pending.clear()
                for rem_uid, _ in remaining:
                    self.item_status.emit(rem_uid, "canceled", "Canceled")
                break
            if success:
                ok += 1
                self.item_status.emit(uid, "done", note)
            else:
                fail += 1
                self.item_status.emit(uid, "error", note)

        self.progress.emit(100 if not self._cancel.is_set() else 0, self._tr("msg_done_batch").format(ok=ok, fail=fail))
        self.all_done.emit(ok, fail)
