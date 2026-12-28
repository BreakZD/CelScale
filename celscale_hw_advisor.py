from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


# ---------------------------------------------------------------------------
# Subprocess Helper (Windowed EXE Safe)
# ---------------------------------------------------------------------------
def probe_cmd(args: list[str], timeout: int = 20) -> tuple[int, str]:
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


# ---------------------------------------------------------------------------
# Hardware & Engine Inventory Models
# ---------------------------------------------------------------------------
@dataclass
class CPUProfile:
    name: str = "Unknown CPU"
    vendor: str = "unknown"  # amd | intel | unknown
    physical_cores: int = 4
    logical_cores: int = 8
    ram_gb: float = 16.0
    is_high_perf: bool = False


@dataclass
class GPUDevice:
    index: int
    name: str
    vendor: str  # nvidia | amd | intel | unknown
    arch_tier: str
    vram_mb: int = 0
    is_discrete: bool = False
    compute_cap: float = 0.0
    priority_score: int = 0  # Overall compute score (AI / Vulkan / Shaders)
    encode_score: int = 0  # Video encoding speed & codec quality score


@dataclass
class EngineInventory:
    ffmpeg: Optional[Path] = None
    ffprobe: Optional[Path] = None
    nvencc: Optional[Path] = None
    qsvenc: Optional[Path] = None
    vceenc: Optional[Path] = None
    vspipe: Optional[Path] = None
    vs_python: Optional[Path] = None
    rife: Optional[Path] = None
    realesrgan: Optional[Path] = None
    realcugan: Optional[Path] = None
    bfrc_dll: Optional[Path] = None
    bfrc_util: Optional[Path] = None
    avisynth_dll: Optional[Path] = None
    avisynth_dss_dll: Optional[Path] = None  # x64 DirectShowSource.dll plugin
    lav_splitter_ax: Optional[Path] = None
    lav_video_ax: Optional[Path] = None
    lav_audio_ax: Optional[Path] = None
    mpc_hc_exe: Optional[Path] = None  # DirectShow player for BFRC real-time playback
    onnx_model_dir: Optional[Path] = None  # HWEnc-onnx-models dir (rife_ov_models.json)
    onnxruntime_dll: Optional[Path] = None  # beside NVEncC64.exe; enables --vpp-rife-ov
    mpv_exe: Optional[Path] = None
    anime4k_dir: Optional[Path] = None

    rife_models: list[str] = field(default_factory=list)
    realesrgan_models: list[str] = field(default_factory=list)
    realcugan_models: list[str] = field(default_factory=list)
    rife_supports_n: bool = False
    rife_supports_u: bool = False

    nvencc_codecs: set[str] = field(default_factory=set)
    nvencc_has_vsr: bool = False
    nvencc_has_framegen: bool = False
    nvencc_has_fruc: bool = False
    nvencc_has_anime4k: bool = False
    nvencc_anime_shader: Optional[Path] = None
    nvencc_has_rife_ov: bool = False
    nvencc_has_cas: bool = False

    qsvenc_codecs: set[str] = field(default_factory=set)
    qsvenc_has_rife_ov: bool = False
    qsvenc_has_anime4k: bool = False
    qsvenc_has_cas: bool = False

    vceenc_codecs: set[str] = field(default_factory=set)
    vceenc_has_10bit: bool = False
    vceenc_has_rife_ov: bool = False
    vceenc_has_frc: bool = False
    vceenc_has_anime4k: bool = False
    vceenc_has_cas: bool = False

    vsmlrt_backends: set[str] = field(default_factory=set)
    vs_upscalers: set[str] = field(default_factory=set)
    vs_source_plugin: str = ""
    vs_probe_error: str = ""  # why import vsmlrt failed, when it did

    ffmpeg_has_fps_mode: bool = False
    ffmpeg_has_libvmaf: bool = False
    ffmpeg_has_cas: bool = False
    ffmpeg_has_avisynth: bool = False


@dataclass
class SystemProfile:
    cpu: CPUProfile = field(default_factory=CPUProfile)
    gpus: list[GPUDevice] = field(default_factory=list)
    vulkan_order_verified: bool = False
    working_encoders: list[str] = field(default_factory=list)
    tenbit_encoders: set[str] = field(default_factory=set)
    uhq_encoders: set[str] = field(default_factory=set)
    tier_label: str = "Detecting..."
    best_gpu_index: int = 0
    best_encode_gpu_index: int = 0
    engines: EngineInventory = field(default_factory=EngineInventory)

    @property
    def gpu_names(self) -> list[str]:
        return [g.name for g in self.gpus]

    def get_gpu(self, index: int) -> Optional[GPUDevice]:
        for g in self.gpus:
            if g.index == index:
                return g
        return self.gpus[0] if self.gpus else None


@dataclass
class AutoRouteDecision:
    route_id: str  # direct_pass | nvencc_zero_disk | qsvenc_zero_disk | vceenc_zero_disk | bfrc_dshow | vspipe_pipe | ncnn_chunked
    route_label_en: str
    route_label_ko: str
    reason_en: str
    reason_ko: str
    upgrade_hint_en: str
    upgrade_hint_ko: str
    gpu_index: int  # Compute / AI / Interpolation GPU index
    encode_gpu_index: int  # Video Encode GPU index (can differ in heterogeneous multi-GPU!)
    is_heterogeneous: bool
    encoder: str
    codec: str
    use_10bit: bool
    use_uhq: bool
    encoder_preset: str  # fast | balanced | quality
    interp_backend: str
    upscale_backend: str
    tile_size: int
    ncnn_threads: str
    chunk_sec: int
    use_rife_uhd: bool


@dataclass
class PlayerPlan:
    gpu_index: int
    gpu_name: str
    vo: str  # gpu-next | gpu
    gpu_api: str  # vulkan | d3d11
    hwdec: str  # auto-safe | no
    shader_tier: str  # hq | balanced | fast | off
    interpolation: bool
    tscale: str  # oversample | mitchell
    reason_en: str
    reason_ko: str


# ---------------------------------------------------------------------------
# GPU Architecture & 3-Axis Scoring (Compute vs Video Encode vs Legacy BFRC)
# ---------------------------------------------------------------------------
def is_legacy_amd_bfrc_gpu(gpu: Optional[GPUDevice]) -> bool:
    if gpu is None or gpu.vendor != "amd":
        return False
    return gpu.arch_tier in {"AMD_POLARIS_LEGACY", "AMD_IGPU_LEGACY"}


# Bluesky FRC (official spec, bluesky-soft.com/en/BlueskyFRC.html, checked 2026-12-25):
# input 24p/25p/30p/50p/60p/60i; output 60p/72p/75p/100p/120p/144p/240p, x2 and x4
# (x2 added for AMD GCN in v5.0.0). Anything else cannot be produced by the filter,
# so the BFRC encode route must not be selected for it.
BFRC_INPUT_FPS = (23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0)
BFRC_OUTPUT_FPS = (60.0, 72.0, 75.0, 100.0, 120.0, 144.0, 240.0)


def bfrc_supports_rates(src_fps: float, out_fps: float) -> bool:
    """True when BFRC can actually convert src_fps -> out_fps (not a frame dup)."""
    if src_fps <= 0 or out_fps <= src_fps + 0.5:
        return False
    if not any(abs(src_fps - f) <= 0.6 for f in BFRC_INPUT_FPS):
        return False
    if any(abs(out_fps - f) <= 0.6 for f in BFRC_OUTPUT_FPS):
        return True
    ratio = out_fps / src_fps
    return abs(ratio - 2.0) <= 0.04 or abs(ratio - 4.0) <= 0.04


def _is_x64_path(path: Path) -> bool:
    parts = {part.lower() for part in path.parts}
    if parts & {"x86", "win32", "x86-win7", "x86-xp", "x64-win7", "x64-xp"}:
        return False
    return True


def find_x64_file(names: list[str], search_roots: list[Path]) -> Optional[Path]:
    """Like find_executable, but never returns a 32-bit / legacy-OS variant.

    The AviSynth+ files-only pack contains x86\\AviSynth.dll next to
    x64\\AviSynth.dll; a plain rglob can return the x86 one first, which a
    64-bit ffmpeg then fails to load ("Invalid data found when processing
    input"). Prefer paths that explicitly say x64.
    """
    matches: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for name in names:
            try:
                matches.extend(m for m in root.rglob(name) if m.is_file() and _is_x64_path(m))
            except OSError:
                continue
    if not matches:
        return None
    matches.sort(key=lambda m: (0 if "x64" in {p.lower() for p in m.parts} else 1, len(str(m))))
    return matches[0]


def classify_gpu(name: str, vram_mb: int = 0, compute_cap: float = 0.0) -> tuple[str, str, bool, int, int]:
    """Returns (vendor, arch_tier, is_discrete, compute_score, encode_score)."""
    low = name.lower()
    if "microsoft basic" in low or "virtual" in low or "remote display" in low:
        return "unknown", "VIRTUAL_GPU", False, 1, 1

    # NVIDIA (Compute + NVENC AV1/HEVC UHQ)
    if any(k in low for k in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")):
        is_laptop = "laptop" in low or "max-q" in low or "mobile" in low
        if compute_cap >= 12.0 or re.search(r"\brtx\s*50\d{2}", low):
            base = 140 if not is_laptop else 120
            if "5090" in low:
                base += 20
            elif "5080" in low:
                base += 14
            elif "5070" in low:
                base += 8
            elif "5060" in low:
                base -= 22
            elif "5050" in low:
                base -= 34
            return "nvidia", "NVIDIA_BLACKWELL", True, base, 145
        if compute_cap >= 8.9 or re.search(r"\brtx\s*40\d{2}", low):
            base = 115 if not is_laptop else 100
            if "4090" in low:
                base += 16
            elif "4080" in low:
                base += 10
            elif "4070" in low:
                base += 2
            elif "4060" in low:
                base -= 14
            elif "4050" in low:
                base -= 26
            return "nvidia", "NVIDIA_ADA", True, base, 130
        if compute_cap >= 8.0 or re.search(r"\brtx\s*30\d{2}", low):
            base = 92 if not is_laptop else 80
            if "3090" in low:
                base += 14
            elif "3080" in low:
                base += 8
            elif "3060" in low:
                base -= 12
            elif "3050" in low:
                base -= 24
            return "nvidia", "NVIDIA_AMPERE", True, base, 102
        if compute_cap >= 7.5 or re.search(r"\brtx\s*20\d{2}|\bgtx\s*16\d{2}", low):
            base = 76 if not is_laptop else 66
            if "2080" in low:
                base += 10
            elif "2060" in low:
                base -= 8
            elif "1650" in low or "1630" in low:
                base -= 20
            return "nvidia", "NVIDIA_TURING", True, base, 90
        if re.search(r"\bmx\s*[1-5]\d{2}\b", low):
            return "nvidia", "NVIDIA_LEGACY", True, 30, 55
        return "nvidia", "NVIDIA_LEGACY", True, 52, 65

    # AMD (RDNA4 RX 9000 -> RDNA3 RX 7000 -> RDNA2 RX 6000 -> Polaris RX 400/500 & Ryzen iGPUs)
    if any(k in low for k in ("amd", "radeon", "rx ")):
        if re.search(r"\brx\s*90\d{2}", low):
            c_base = 118 if "9070" in low else 100
            return "amd", "AMD_RDNA4", True, c_base, 122
        if re.search(r"\brx\s*7[6-9]\d{2}", low):
            c_base = 106 if "7900" in low else (100 if "7800" in low else (88 if "7600" in low else 96))
            return "amd", "AMD_RDNA3_DGPU", True, c_base, 106
        if re.search(r"\brx\s*6[4-9]\d{2}", low):
            c_base = 90 if "6900" in low or "6950" in low else (84 if "6800" in low else (66 if "6600" in low or "6500" in low or "6400" in low else 78))
            return "amd", "AMD_RDNA2_DGPU", True, c_base, 82
        if re.search(r"\brx\s*[45][5-9]0\b|\brx\s*vega\b|\br9\s*|\br7\s*", low):
            return "amd", "AMD_POLARIS_LEGACY", True, 44, 48
        if any(k in low for k in ("890m", "880m", "8060s", "8050s", "780m", "760m", "740m", "z1 extreme", "z2")):
            return "amd", "AMD_RDNA3_IGPU", False, 52, 92
        if any(k in low for k in ("680m", "660m", "radeon(tm) graphics", "radeon graphics")):
            return "amd", "AMD_RDNA2_IGPU", False, 34, 74
        if "vega" in low:
            return "amd", "AMD_IGPU_LEGACY", False, 26, 42
        return "amd", "AMD_DISCRETE", True, 65, 76

    # Intel (Battlemage B-series, Alchemist A-series, Core Ultra Arc iGPU, Iris Xe, UHD)
    if any(k in low for k in ("intel", "arc", "iris", "uhd", "hd graphics")):
        if re.search(r"\barc.*b[5-9]\d{2}", low):
            return "intel", "INTEL_BMG_ARC", True, 94, 126
        if re.search(r"\barc.*a[3-7]\d{2}", low):
            return "intel", "INTEL_ACM_ARC", True, 80, 118
        if any(k in low for k in ("arc", "140t", "130t", "140v", "130v")):
            return "intel", "INTEL_ARC_IGPU", False, 54, 114
        if "iris" in low:
            return "intel", "INTEL_IRIS_IGPU", False, 34, 88
        return "intel", "INTEL_UHD_IGPU", False, 24, 78

    return "unknown", "GENERIC_GPU", vram_mb >= 4096, 35, 35


def gpu_priority(name: str) -> int:
    return classify_gpu(name)[3]


# ---------------------------------------------------------------------------
# Deep System Profiler (AMD/Intel CPU, RAM, All GPUs & Exact VRAM)
# ---------------------------------------------------------------------------
def detect_cpu_profile() -> CPUProfile:
    logical = os.cpu_count() or 4
    cpu = CPUProfile(name="Generic CPU", vendor="unknown", physical_cores=max(1, logical // 2), logical_cores=logical, ram_gb=16.0)
    if os.name == "nt":
        ps = (
            "$c = Get-CimInstance Win32_Processor | Select-Object -First 1; "
            "$m = Get-CimInstance Win32_ComputerSystem | Select-Object -First 1; "
            "Write-Output \"$($c.Name)|$($c.NumberOfCores)|$($c.NumberOfLogicalProcessors)|$($m.TotalPhysicalMemory)\""
        )
        rc, out = probe_cmd(["powershell", "-NoProfile", "-Command", ps], timeout=10)
        if rc == 0:
            for ln in out.splitlines():
                if "|" in ln:
                    parts = [p.strip() for p in ln.split("|")]
                    if len(parts) >= 4:
                        cpu.name = parts[0] or cpu.name
                        try:
                            cpu.physical_cores = max(1, int(parts[1]))
                        except ValueError:
                            pass
                        try:
                            cpu.logical_cores = max(cpu.physical_cores, int(parts[2]))
                        except ValueError:
                            pass
                        try:
                            cpu.ram_gb = round(int(parts[3]) / (1024.0 ** 3), 1)
                        except ValueError:
                            pass
                    break
    low = cpu.name.lower()
    if any(k in low for k in ("amd", "ryzen", "epyc", "threadripper")):
        cpu.vendor = "amd"
    elif any(k in low for k in ("intel", "core", "xeon")):
        cpu.vendor = "intel"
    cpu.is_high_perf = cpu.physical_cores >= 8 and cpu.ram_gb >= 14.0
    return cpu


def _query_nvidia_smi() -> dict[str, tuple[int, float]]:
    exe = shutil.which("nvidia-smi") or shutil.which("nvidia-smi.exe")
    if not exe and os.name == "nt":
        cand = Path(r"C:\Windows\System32\nvidia-smi.exe")
        if cand.is_file():
            exe = str(cand)
    if not exe:
        return {}
    rc, out = probe_cmd(
        [exe, "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
        timeout=8,
    )
    info: dict[str, tuple[int, float]] = {}
    if rc == 0:
        for ln in out.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 3:
                try:
                    vram = int(float(parts[1]))
                except ValueError:
                    vram = 0
                try:
                    cc = float(parts[2])
                except ValueError:
                    cc = 0.0
                info[parts[0].lower()] = (vram, cc)
    return info


def _query_windows_registry_vram() -> dict[str, int]:
    if os.name != "nt":
        return {}
    ps = (
        "$items = Get-ItemProperty -Path 'HKLM:\\SYSTEM\\ControlSet001\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue; "
        "foreach ($i in $items) { "
        "  if ($i.DriverDesc) { "
        "    $m = $i.'HardwareInformation.qwMemorySize'; "
        "    if (-not $m) { $m = $i.'HardwareInformation.MemorySize' }; "
        "    if ($m -is [byte[]]) { $m = [BitConverter]::ToUInt32($m, 0) }; "
        "    Write-Output \"$($i.DriverDesc)|$m\" "
        "  } "
        "}"
    )
    rc, out = probe_cmd(["powershell", "-NoProfile", "-Command", ps], timeout=10)
    res: dict[str, int] = {}
    if rc == 0:
        for ln in out.splitlines():
            if "|" not in ln:
                continue
            nm, raw = ln.rsplit("|", 1)
            try:
                mb = int(int(raw.strip()) / (1024 * 1024))
                if mb > 0:
                    res[nm.strip().lower()] = mb
            except ValueError:
                continue
    return res


def _match_vram(name: str, nv_map: dict[str, tuple[int, float]], reg_map: dict[str, int]) -> tuple[int, float]:
    low = name.lower()
    if low in nv_map:
        return nv_map[low]
    for k, val in nv_map.items():
        if k in low or low in k:
            return val
    if low in reg_map:
        return reg_map[low], 0.0
    for k, mb in reg_map.items():
        if k in low or low in k:
            return mb, 0.0
    m = re.search(r"\((\d+)\s*gb\)", low)
    if m:
        return int(m.group(1)) * 1024, 0.0
    return 0, 0.0


def detect_gpu_devices() -> tuple[list[GPUDevice], bool]:
    nv_map = _query_nvidia_smi()
    reg_map = _query_windows_registry_vram()

    raw_names: list[str] = []
    vulkan_verified = False

    vk_exe = shutil.which("vulkaninfo") or shutil.which("vulkaninfo.exe")
    if vk_exe:
        rc, out = probe_cmd([vk_exe, "--summary"], timeout=10)
        if rc == 0:
            found = re.findall(r"deviceName\s*=\s*(.+)", out)
            names = [n.strip() for n in found if n.strip()]
            if names:
                raw_names = names
                vulkan_verified = True

    if not raw_names and os.name == "nt":
        rc, out = probe_cmd(
            ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
            timeout=10,
        )
        if rc == 0:
            raw_names = [ln.strip() for ln in out.splitlines() if ln.strip()]

    devices: list[GPUDevice] = []
    for i, nm in enumerate(raw_names):
        # Software Vulkan ICDs (llvmpipe/SwiftShader) enumerate as devices
        # but must never be picked; keep the original index for the rest so
        # ncnn -g indices still match Vulkan enumeration.
        if vulkan_verified and any(k in nm.lower() for k in ("llvmpipe", "swiftshader", "microsoft basic", "software")):
            continue
        vram_mb, cc = _match_vram(nm, nv_map, reg_map)
        vendor, arch, discrete, c_prio, e_prio = classify_gpu(nm, vram_mb, cc)
        if vram_mb >= 16000:
            c_prio += 6
        elif vram_mb >= 8000:
            c_prio += 3
        devices.append(
            GPUDevice(
                index=i,
                name=nm,
                vendor=vendor,
                arch_tier=arch,
                vram_mb=vram_mb,
                is_discrete=discrete,
                compute_cap=cc,
                priority_score=c_prio,
                encode_score=e_prio,
            )
        )
    return devices, vulkan_verified


# ---------------------------------------------------------------------------
# Deep Backend Discovery (All Encoders, AI Engines, BFRC, AviSynth+, mpv, Anime4K)
# ---------------------------------------------------------------------------
def find_executable(names: list[str], search_roots: list[Path]) -> Optional[Path]:
    for root in search_roots:
        if not root.exists():
            continue
        for name in names:
            direct = root / name
            if direct.is_file():
                return direct
        for name in names:
            try:
                for match in root.rglob(name):
                    if not match.is_file():
                        continue
                    # Staging/backup/download residue must never win over
                    # the real install (a stale vspipe there caused a
                    # reinstall loop: probe failed, installer wrote to
                    # bin/, discovery kept picking the stale copy).
                    if any(part in {"_downloads", ".bfrc_staging", ".bfrc_backup"}
                           or part.startswith((".celscale_old_", ".celscale_new_"))
                           for part in match.parts):
                        continue
                    return match
            except OSError:
                continue
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def _probe_vapoursynth(vspipe: Path) -> tuple[Optional[Path], set[str], str, str]:
    """Probe vs-mlrt backends with the portable python beside vspipe.

    Only that interpreter counts: falling back to a system python made
    sys.path point elsewhere, import vsmlrt failed, and the installer
    reinstalled everything on every launch. The import error is returned
    instead of swallowed, so a missing numpy is not misread as a missing
    TensorRT.
    """
    candidates = [p for p in (vspipe.parent / "python.exe",
                              vspipe.parent.parent / "python.exe") if p.is_file()]
    if not candidates:
        return None, set(), "", "no python.exe beside vspipe (portable VapourSynth incomplete)"
    check_code = (
        "import json, sys, os; sys.path.insert(0, os.path.join(os.path.dirname(sys.executable), 'vs-plugins')); sys.path.insert(0, os.path.dirname(sys.executable)); import vapoursynth as vs; c = vs.core; "
        "src = 'bs' if hasattr(c,'bs') else ('lsmas' if hasattr(c,'lsmas') else ('ffms2' if hasattr(c,'ffms2') else '')); "
        "b = []; err = ''\n"
        "try:\n"
        "  import vsmlrt\n"
        "  if hasattr(c, 'trt'): b.append('trt')\n"
        "  if hasattr(c, 'ort'): b.append('ort_dml')\n"
        "  if hasattr(c, 'ov'): b.append('ov_gpu')\n"
        "  if hasattr(c, 'ncnn'): b.append('ncnn_vk')\n"
        "except Exception as exc:\n"
        "  err = type(exc).__name__ + ': ' + str(exc)\n"
        "print(json.dumps({'src': src, 'b': b, 'err': err}))"
    )
    import json
    last_err = ""
    for py in candidates:
        rc, out = probe_cmd([str(py), "-c", check_code], timeout=20)
        if rc == 0:
            for ln in reversed(out.splitlines()):
                ln = ln.strip()
                if ln.startswith("{") and ln.endswith("}"):
                    try:
                        data = json.loads(ln)
                    except Exception:
                        continue
                    src = str(data.get("src", ""))
                    if not src and any(vspipe.parent.rglob("*ffms2*.dll")):
                        src = "ffms2"
                    return py, set(data.get("b", [])), src, str(data.get("err", ""))
        last_err = f"probe rc={rc}: {out.strip()[-200:]}"
    return None, set(), "", last_err


_NEGATED = ("not supported", "unsupported", "unavailable", "not available", ": no", "= no", "decode only", "decoder only")


def _codecs_from_text(low: str) -> set[str]:
    """Encode codecs named in rigaya --check-features/--check-hw output.

    Word-boundary, line-scoped, negation-aware: a bare substring scan
    happily reads AV1 out of "AV1 decode only" or "av1: no" lines and
    then routes encodes the hardware cannot do.
    """
    found: set[str] = set()
    patterns = {
        "av1": r"\bav1\b",
        "hevc": r"\bhevc\b|\bh\.?265\b",
        "h264": r"\bh\.?264\b|\bavc\b",
    }
    for line in low.splitlines():
        if any(n in line for n in _NEGATED):
            continue
        for codec, pat in patterns.items():
            if re.search(pat, line):
                found.add(codec)
    return found


def _feature_yes(low: str, *patterns: str) -> bool:
    for line in low.splitlines():
        if any(n in line for n in _NEGATED):
            continue
        if any(re.search(pat, line) for pat in patterns):
            return True
    return False


def _onnxruntime_beside(ep: EngineInventory, exe: Optional[Path]) -> bool:
    """--vpp-rife-ov loads onnxruntime.dll from the encoder's own folder;
    a copy found elsewhere in the tree (vs-mlrt, another encoder) does
    not count for this encoder."""
    if exe is None:
        return False
    if (exe.parent / "onnxruntime.dll").is_file():
        return True
    return ep.onnxruntime_dll is not None and ep.onnxruntime_dll.parent == exe.parent


def _uhq_allowed(sp: SystemProfile, enc: str, codec: str, gpu: Optional[GPUDevice]) -> bool:
    if codec not in {"av1", "hevc"}:
        return False
    if enc in sp.uhq_encoders:  # ffmpeg nvenc, probed with -tune uhq
        return True
    # NVEncC --tune uhq needs an Ada/Blackwell NVENC; Ampere/Turing
    # reject it, so the zero-disk route must not claim UHQ there.
    return (
        enc == "nvencc"
        and gpu is not None
        and gpu.arch_tier in {"NVIDIA_BLACKWELL", "NVIDIA_ADA"}
    )


def discover_engine_inventory(bin_dir: Path, app_dir: Path) -> EngineInventory:
    roots = [bin_dir, app_dir]
    # Look up an existing engine library without redirecting installs or cleanup.
    config = app_dir / "engine-source.txt"
    if config.is_file():
        try:
            shared = Path(config.read_text(encoding="utf-8-sig").strip())
            if shared.is_absolute() and shared.is_dir():
                roots.append(shared)
        except (OSError, ValueError):
            pass
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp = Path(meipass)
        roots.extend([mp / "bin", mp])

    ep = EngineInventory()
    ep.ffmpeg = find_executable(["ffmpeg.exe", "ffmpeg"], roots)
    ep.ffprobe = find_executable(["ffprobe.exe", "ffprobe"], roots)
    ep.nvencc = find_executable(["NVEncC64.exe", "NVEncC.exe", "nvencc"], roots)
    ep.qsvenc = find_executable(["QSVEncC64.exe", "QSVEncC.exe", "qsvencc"], roots)
    ep.vceenc = find_executable(["VCEEncC64.exe", "VCEEncC.exe", "vceencc"], roots)
    ep.vspipe = find_executable(["vspipe.exe", "vspipe"], roots)
    ep.rife = find_executable(["rife-ncnn-vulkan.exe", "rife-ncnn-vulkan"], roots)
    ep.realesrgan = find_executable(["realesrgan-ncnn-vulkan.exe", "realesrgan-ncnn-vulkan"], roots)
    ep.realcugan = find_executable(["realcugan-ncnn-vulkan.exe", "realcugan-ncnn-vulkan"], roots)
    ep.bfrc_dll = find_executable(["BlueskyFRC64.dll"], roots)
    ep.bfrc_util = find_executable(["BlueskyFRCUtil.exe"], roots)
    ep.avisynth_dll = find_x64_file(["AviSynth.dll"], roots)
    ep.avisynth_dss_dll = find_x64_file(["DirectShowSource.dll"], roots)
    ep.lav_splitter_ax = find_x64_file(["LAVSplitter.ax"], roots)
    ep.lav_video_ax = find_x64_file(["LAVVideo.ax"], roots)
    ep.lav_audio_ax = find_x64_file(["LAVAudio.ax"], roots)
    ep.mpc_hc_exe = find_executable(["mpc-hc64.exe", "mpc-hc.exe"], roots)
    _rife_manifest = find_executable(["rife_ov_models.json"], roots)
    ep.onnx_model_dir = _rife_manifest.parent if _rife_manifest else None
    ep.onnxruntime_dll = None
    for _enc_exe in (ep.nvencc, ep.qsvenc, ep.vceenc):
        if _enc_exe is not None and (_enc_exe.parent / "onnxruntime.dll").is_file():
            ep.onnxruntime_dll = _enc_exe.parent / "onnxruntime.dll"
            break
    if ep.onnxruntime_dll is None:
        ep.onnxruntime_dll = find_executable(["onnxruntime.dll"], roots)
    if not ep.avisynth_dll and os.name == "nt":
        sys_avs = Path(r"C:\Windows\System32\AviSynth.dll")
        if sys_avs.is_file():
            ep.avisynth_dll = sys_avs

    ep.mpv_exe = find_executable(["mpv.exe", "mpv"], roots)
    for root in roots:
        shader_dir = root / "shaders"
        if shader_dir.is_dir() and any(shader_dir.rglob("*.glsl")):
            ep.anime4k_dir = shader_dir
            break

    if ep.rife:
        base = ep.rife.parent
        ep.rife_models = sorted(d.name for d in base.iterdir() if d.is_dir() and d.name.lower().startswith("rife"))
        _, out = probe_cmd([str(ep.rife), "-h"], timeout=10)
        low = out.lower()
        ep.rife_supports_n = " -n " in low or "\n  -n " in low or "num frame" in low or "num-frame" in low
        ep.rife_supports_u = " -u " in low or "uhd" in low

    if ep.realesrgan:
        mdir = ep.realesrgan.parent / "models"
        if mdir.is_dir():
            ep.realesrgan_models = sorted(
                {p.stem for p in mdir.glob("*.bin") if (mdir / f"{p.stem}.param").is_file()}
            )

    if ep.realcugan:
        base = ep.realcugan.parent
        ep.realcugan_models = sorted(d.name for d in base.iterdir() if d.is_dir() and d.name.lower().startswith("models-"))

    if ep.nvencc:
        rc_f, out_f = probe_cmd([str(ep.nvencc), "--check-features"], timeout=15)
        rc_o, out_o = probe_cmd([str(ep.nvencc), "--option-list"], timeout=10)
        low_f = out_f.lower()
        low_o = out_o.lower() if rc_o == 0 else ""
        if rc_f == 0:
            ep.nvencc_codecs.update(_codecs_from_text(low_f))
            if not ep.nvencc_codecs:
                ep.nvencc_codecs.update({"hevc", "h264"})
        combined = low_f + "\n" + low_o
        ep.nvencc_has_vsr = "ngx-vsr" in combined or _feature_yes(low_f, r"\bvsr\b")
        ep.nvencc_has_framegen = "vpp-nvvfx-framegen" in combined
        ep.nvencc_has_fruc = "vpp-fruc" in combined
        ep.nvencc_has_anime4k = "vpp-anime4k-shader" in combined
        if "vpp-libplacebo-shader" in combined and ep.anime4k_dir:
            ep.nvencc_anime_shader = next(ep.anime4k_dir.rglob("Anime4K_Upscale_CNN_x2_M.glsl"), None)
        ep.nvencc_has_rife_ov = "vpp-rife-ov" in combined
        ep.nvencc_has_cas = "vpp-cas" in combined

    if ep.qsvenc:
        rc_f, out_f = probe_cmd([str(ep.qsvenc), "--check-features"], timeout=15)
        rc_o, out_o = probe_cmd([str(ep.qsvenc), "--option-list"], timeout=10)
        low_f = out_f.lower()
        low_o = out_o.lower() if rc_o == 0 else ""
        if rc_f == 0:
            ep.qsvenc_codecs.update(_codecs_from_text(low_f))
        combined = low_f + "\n" + low_o
        ep.qsvenc_has_rife_ov = "vpp-rife-ov" in combined
        ep.qsvenc_has_anime4k = "vpp-anime4k-shader" in combined
        ep.qsvenc_has_cas = "vpp-cas" in combined

    if ep.vceenc:
        rc_f, out_f = probe_cmd([str(ep.vceenc), "--check-features"], timeout=15)
        rc_o, out_o = probe_cmd([str(ep.vceenc), "--option-list"], timeout=10)
        low_f = out_f.lower()
        low_o = out_o.lower() if rc_o == 0 else ""
        if rc_f == 0:
            ep.vceenc_codecs.update(_codecs_from_text(low_f))
            ep.vceenc_has_10bit = _feature_yes(low_f, r"\b10\s*-?bit\b", r"\bmain10\b", r"\bp010\b")
        combined = low_f + "\n" + low_o
        ep.vceenc_has_rife_ov = "vpp-rife-ov" in combined
        ep.vceenc_has_frc = "vpp-frc" in combined
        ep.vceenc_has_anime4k = "vpp-anime4k-shader" in combined
        ep.vceenc_has_cas = "vpp-cas" in combined

    if ep.vspipe:
        ep.vs_python, ep.vsmlrt_backends, ep.vs_source_plugin, ep.vs_probe_error = _probe_vapoursynth(ep.vspipe)
        models = ep.vspipe.parent / "vs-plugins" / "models"
        if (models / "RealESRGANv2" / "RealESRGANv2-animevideo-xsx2.onnx").is_file():
            ep.vs_upscalers.add("realesrgan")
        if (models / "cugan" / "up2x-latest-no-denoise.onnx").is_file():
            ep.vs_upscalers.add("realcugan")

    if ep.ffmpeg:
        _, out_h = probe_cmd([str(ep.ffmpeg), "-h", "full"], timeout=15)
        ep.ffmpeg_has_fps_mode = "-fps_mode" in out_h
        _, out_f = probe_cmd([str(ep.ffmpeg), "-hide_banner", "-filters"], timeout=15)
        ep.ffmpeg_has_libvmaf = bool(re.search(r"\blibvmaf\b", out_f))
        ep.ffmpeg_has_cas = bool(re.search(r"\bcas\b", out_f))
        _, out_d = probe_cmd([str(ep.ffmpeg), "-hide_banner", "-demuxers"], timeout=15)
        ep.ffmpeg_has_avisynth = bool(re.search(r"\bavisynth\b", out_d))

    return ep


def probe_system_profile(bin_dir: Path, app_dir: Path) -> SystemProfile:
    sp = SystemProfile()
    sp.cpu = detect_cpu_profile()
    sp.engines = discover_engine_inventory(bin_dir, app_dir)
    sp.gpus, sp.vulkan_order_verified = detect_gpu_devices()
    if sp.gpus:
        sp.best_gpu_index = max(sp.gpus, key=lambda g: g.priority_score).index
        sp.best_encode_gpu_index = max(sp.gpus, key=lambda g: g.encode_score).index

    if sp.engines.nvencc:
        rc, out = probe_cmd([str(sp.engines.nvencc), "--check-hw"], timeout=10)
        low = out.lower()
        # Note: rigaya NVEncC outputs "Avaliable Codec(s)" (typo) on many builds
        if rc == 0 and any(k in low for k in ("available", "avaliable", "h.264", "hevc", "av1", "#0:")):
            sp.working_encoders.append("nvencc")
            # --check-hw is ground truth for THIS GPU. --option-list only
            # says the binary knows the option: on Pascal/Maxwell it still
            # lists ngx-vsr/fruc/framegen/av1 the hardware cannot do, and
            # routing on that wastes attempts before chunk fallback.
            sp.engines.nvencc_has_vsr = bool(re.search(r"ngx\s*:\s*yes", low))
            sp.engines.nvencc_has_fruc = bool(re.search(r"nvof\s+fruc\s*:\s*yes", low))
            sp.engines.nvencc_has_framegen = bool(re.search(r"nvvfx\s*:\s*yes", low))
            sp.engines.nvencc_codecs = _codecs_from_text(low)
            nv_gpu = next((g for g in sp.gpus if g.vendor == "nvidia"), None)
            if nv_gpu is None or nv_gpu.arch_tier != "NVIDIA_LEGACY":
                # Maxwell HEVC encode is 8-bit only; Pascal+ does Main10.
                # Legacy tier lumps both, so stay conservative here (the
                # ffmpeg p010 probe still enables 10-bit when it works).
                sp.tenbit_encoders.add("nvencc")
    if "nvencc" not in sp.working_encoders:
        # --option-list only proves the binary knows the flags; without a
        # passing --check-hw the GPU capability is unproven, so do not let
        # labels/routes claim FrameGen/VSR on this machine.
        sp.engines.nvencc_has_vsr = False
        sp.engines.nvencc_has_framegen = False
        sp.engines.nvencc_has_fruc = False
    if sp.engines.qsvenc:
        rc, out = probe_cmd([str(sp.engines.qsvenc), "--check-hw"], timeout=10)
        low = out.lower()
        hw_codecs = _codecs_from_text(low)
        if rc == 0 and hw_codecs:
            sp.working_encoders.append("qsvenc")
            sp.engines.qsvenc_codecs = hw_codecs
            sp.tenbit_encoders.add("qsvenc")
    if sp.engines.vceenc:
        rc, out = probe_cmd([str(sp.engines.vceenc), "--check-hw"], timeout=10)
        low = out.lower()
        hw_codecs = _codecs_from_text(low)
        if rc == 0 and hw_codecs:
            sp.working_encoders.append("vceenc")
            sp.engines.vceenc_codecs = hw_codecs
            if sp.engines.vceenc_has_10bit:
                sp.tenbit_encoders.add("vceenc")

    candidates = [
        "av1_nvenc", "hevc_nvenc", "h264_nvenc",
        "av1_qsv", "hevc_qsv", "h264_qsv",
        "av1_amf", "hevc_amf", "h264_amf",
        "libsvtav1", "libx265", "libx264",
    ]
    if sp.engines.ffmpeg:
        _, enc_list = probe_cmd([str(sp.engines.ffmpeg), "-hide_banner", "-encoders"], timeout=15)
        for enc in candidates:
            if not re.search(rf"\b{re.escape(enc)}\b", enc_list):
                continue
            if enc.startswith("lib"):
                sp.working_encoders.append(enc)
                if enc in {"libx265", "libsvtav1"}:
                    sp.tenbit_encoders.add(enc)
                continue
            rc, _ = probe_cmd(
                [
                    str(sp.engines.ffmpeg), "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=256x256:r=24:d=0.1",
                    "-frames:v", "2", "-c:v", enc, "-f", "null", "-",
                ],
                timeout=12,
            )
            if rc != 0:
                continue
            sp.working_encoders.append(enc)
            if "h264" not in enc:
                rc10, _ = probe_cmd(
                    [
                        str(sp.engines.ffmpeg), "-hide_banner", "-loglevel", "error",
                        "-f", "lavfi", "-i", "color=c=black:s=256x256:r=24:d=0.1",
                        "-frames:v", "2", "-pix_fmt", "p010le", "-c:v", enc, "-f", "null", "-",
                    ],
                    timeout=12,
                )
                if rc10 == 0:
                    sp.tenbit_encoders.add(enc)
            if enc in {"av1_nvenc", "hevc_nvenc"}:
                rc_uhq, _ = probe_cmd(
                    [
                        str(sp.engines.ffmpeg), "-hide_banner", "-loglevel", "error",
                        "-f", "lavfi", "-i", "color=c=black:s=256x256:r=24:d=0.25",
                        "-frames:v", "6", "-c:v", enc, "-preset", "p7", "-tune", "uhq", "-bf", "4", "-f", "null", "-",
                    ],
                    timeout=12,
                )
                if rc_uhq == 0:
                    sp.uhq_encoders.add(enc)

    top_gpu = sp.get_gpu(sp.best_gpu_index)
    enc_gpu = sp.get_gpu(sp.best_encode_gpu_index)
    if top_gpu and top_gpu.arch_tier == "NVIDIA_BLACKWELL":
        sp.tier_label = "RTX 50 Blackwell" + (" UHQ" if sp.uhq_encoders else "")
    elif top_gpu and top_gpu.arch_tier == "NVIDIA_ADA":
        sp.tier_label = "RTX 40 Ada" + (" UHQ" if sp.uhq_encoders else "")
    elif top_gpu and top_gpu.vendor == "nvidia":
        sp.tier_label = "NVIDIA RTX/GTX"
    elif top_gpu and top_gpu.arch_tier == "AMD_RDNA4":
        sp.tier_label = "AMD RX 9000 RDNA4"
    elif top_gpu and top_gpu.arch_tier == "AMD_RDNA3_DGPU":
        sp.tier_label = "AMD Radeon RX 7000"
    elif top_gpu and top_gpu.arch_tier == "AMD_POLARIS_LEGACY":
        if enc_gpu and enc_gpu.index != top_gpu.index and enc_gpu.encode_score >= 70:
            sp.tier_label = f"Hybrid BFRC + {enc_gpu.vendor.upper()}"
        else:
            sp.tier_label = "AMD Polaris (BFRC)"
    elif top_gpu and top_gpu.arch_tier == "AMD_RDNA3_IGPU":
        sp.tier_label = "AMD RDNA3 APU"
    elif top_gpu and top_gpu.arch_tier in {"INTEL_BMG_ARC", "INTEL_ACM_ARC"}:
        sp.tier_label = "Intel Arc dGPU"
    elif top_gpu and top_gpu.arch_tier == "INTEL_ARC_IGPU":
        sp.tier_label = "Intel Arc iGPU"
    elif any(e.endswith("_qsv") for e in sp.working_encoders):
        sp.tier_label = "Intel QuickSync"
    elif any(e.endswith("_amf") for e in sp.working_encoders):
        sp.tier_label = "AMD AMF"
    else:
        v_tag = sp.cpu.vendor.upper() if sp.cpu.vendor != "unknown" else "CPU"
        sp.tier_label = f"{v_tag} ({sp.cpu.physical_cores}C)"
    return sp


# ---------------------------------------------------------------------------
# Autonomous Multi-GPU Pipeline & Real-Time Player Advisor
# ---------------------------------------------------------------------------
def _auto_tuning_for_hw(gpu: Optional[GPUDevice], cpu: CPUProfile, src_w: int, src_h: int) -> tuple[int, str, int, bool]:
    vram = gpu.vram_mb if gpu else 0
    discrete = gpu.is_discrete if gpu else False

    if discrete and vram >= 15000:
        tile, threads, chunk = 0, "2:2:2", 60
    elif discrete and vram >= 7500:
        tile, threads, chunk = 400, "2:2:2" if cpu.logical_cores >= 8 else "1:2:2", 45
    elif vram >= 5500 or (gpu and gpu.arch_tier in {"INTEL_ARC_IGPU", "AMD_RDNA3_IGPU"}):
        tile, threads, chunk = 200, "1:2:2" if cpu.logical_cores >= 8 else "1:1:1", 30
    else:
        tile, threads, chunk = 100, "1:1:1", 25

    if cpu.ram_gb < 12.0:
        chunk = min(chunk, 25)
    use_uhd = max(src_w, src_h) >= 2160
    return tile, threads, chunk, use_uhd


def _pick_encoder_for_vendor(
    sp: SystemProfile,
    vendor: str,
    codec_override: str,
    prefer_ffmpeg_only: bool = False,
) -> Optional[tuple[str, str]]:
    ep = sp.engines
    codec_order = [codec_override] if codec_override != "auto" else ["av1", "hevc", "h264"]
    v_map = {
        "nvidia": {
            "av1": ["av1_nvenc", "nvencc"],
            "hevc": ["hevc_nvenc", "nvencc"],
            "h264": ["h264_nvenc", "nvencc"],
        },
        "intel": {
            "av1": ["av1_qsv", "qsvenc"],
            "hevc": ["hevc_qsv", "qsvenc"],
            "h264": ["h264_qsv", "qsvenc"],
        },
        "amd": {
            "av1": ["av1_amf", "vceenc"],
            "hevc": ["hevc_amf", "vceenc"],
            "h264": ["h264_amf", "vceenc"],
        },
    }
    if vendor not in v_map:
        return None
    for c in codec_order:
        for cand in v_map[vendor][c]:
            if prefer_ffmpeg_only and cand in {"nvencc", "qsvenc", "vceenc"}:
                continue
            if cand not in sp.working_encoders:
                continue
            if cand == "nvencc" and ep.nvencc_codecs and c not in ep.nvencc_codecs:
                continue
            if cand == "qsvenc" and ep.qsvenc_codecs and c not in ep.qsvenc_codecs:
                continue
            if cand == "vceenc" and ep.vceenc_codecs and c not in ep.vceenc_codecs:
                continue
            return c, cand
    return None


def _pick_codec_and_encoder(
    sp: SystemProfile,
    strategy: str,
    codec_override: str,
    encoder_override: str,
    prefer_standalone: Optional[str] = None,
    prefer_vendor: Optional[str] = None,
    ffmpeg_only: bool = False,
) -> tuple[str, str]:
    ep = sp.engines
    if encoder_override != "auto" and encoder_override in sp.working_encoders:
        enc = encoder_override
        if enc in {"nvencc", "qsvenc", "vceenc"}:
            supp = ep.nvencc_codecs if enc == "nvencc" else (ep.qsvenc_codecs if enc == "qsvenc" else ep.vceenc_codecs)
            if codec_override != "auto" and (not supp or codec_override in supp):
                return codec_override, enc
            for c in ("av1", "hevc", "h264"):
                if not supp or c in supp:
                    return c, enc
            return "hevc", enc
        if "av1" in enc:
            return "av1", enc
        if "hevc" in enc or "265" in enc:
            return "hevc", enc
        return "h264", enc

    if strategy == "max_comp":
        if codec_override in {"auto", "av1"} and "libsvtav1" in sp.working_encoders and sp.cpu.physical_cores >= 6 and sp.cpu.ram_gb >= 10.0:
            return "av1", "libsvtav1"
        if codec_override in {"auto", "hevc"} and "libx265" in sp.working_encoders:
            return "hevc", "libx265"
        return "h264", "libx264"

    if prefer_standalone and not ffmpeg_only and prefer_standalone in sp.working_encoders:
        supp = (
            ep.nvencc_codecs if prefer_standalone == "nvencc"
            else (ep.qsvenc_codecs if prefer_standalone == "qsvenc" else ep.vceenc_codecs)
        )
        order = [codec_override] if codec_override != "auto" else ["av1", "hevc", "h264"]
        for c in order:
            if not supp or c in supp:
                return c, prefer_standalone

    if prefer_vendor:
        picked = _pick_encoder_for_vendor(sp, prefer_vendor, codec_override, prefer_ffmpeg_only=ffmpeg_only)
        if picked:
            return picked

    for g in sorted(sp.gpus, key=lambda d: d.encode_score, reverse=True):
        picked = _pick_encoder_for_vendor(sp, g.vendor, codec_override, prefer_ffmpeg_only=ffmpeg_only)
        if picked:
            return picked

    for c, cand in (("av1", "libsvtav1"), ("hevc", "libx265"), ("h264", "libx264")):
        if codec_override in {"auto", c} and cand in sp.working_encoders:
            return c, cand
    return "h264", (sp.working_encoders[0] if sp.working_encoders else "libx264")


def choose_optimal_route(
    sp: SystemProfile,
    src_w: int,
    src_h: int,
    src_fps: float,
    out_w: int,
    out_h: int,
    out_fps: float,
    content_type: str,
    strategy: str,
    codec_override: str,
    encoder_override: str,
    use_10bit_req: bool,
    pipeline_override: str = "auto",
    upscaler_override: str = "auto",
    gpu_override: int = -1,
    tile_override: int = -1,
    chunk_override: int = 0,
) -> AutoRouteDecision:
    ep = sp.engines
    gpu_idx = gpu_override if any(g.index == gpu_override for g in sp.gpus) else sp.best_gpu_index
    gpu = sp.get_gpu(gpu_idx)
    enc_gpu = sp.get_gpu(sp.best_encode_gpu_index)
    enc_gpu_idx = enc_gpu.index if enc_gpu else gpu_idx

    auto_tile, auto_threads, auto_chunk, use_uhd = _auto_tuning_for_hw(gpu, sp.cpu, src_w, src_h)
    tile_size = auto_tile if tile_override < 0 else tile_override
    chunk_sec = auto_chunk if chunk_override <= 0 else chunk_override

    needs_interp = out_fps > src_fps + 0.5
    needs_upscale = max(out_w / max(1, src_w), out_h / max(1, src_h)) > 1.02
    is_integer_2x = needs_interp and abs((out_fps / max(0.5, src_fps)) - 2.0) < 0.08
    enc_preset = "fast" if strategy == "fast_hw" else ("quality" if strategy in {"quality_ai", "max_comp"} else "balanced")

    want_gan_upscaler = upscaler_override in {"realesrgan", "realcugan"}
    want_vsr = upscaler_override == "ngx-vsr"
    want_anime4k = upscaler_override == "anime4k"
    no_ai_upscale = (upscaler_override == "off") or (not needs_upscale)

    nv_legacy = gpu is not None and gpu.arch_tier == "NVIDIA_LEGACY"
    # RIFE-OV disabled 2026-12-25: upstream fps= bug, multi=5 took ~55min
    # for 26min video and output had striping artifacts even look-off.
    # Chunk RIFE-ncnn is the proven quality path.
    can_nvencc_rife_ov = False
    can_nvencc_fg = ("nvencc" in sp.working_encoders) and (ep.nvencc_has_framegen or ep.nvencc_has_fruc or can_nvencc_rife_ov)
    can_nvencc_up = ("nvencc" in sp.working_encoders) and (ep.nvencc_has_vsr or ep.nvencc_has_anime4k)
    can_vspipe_trt = bool(ep.vspipe and "trt" in ep.vsmlrt_backends)
    can_vspipe_dml = bool(ep.vspipe and "ort_dml" in ep.vsmlrt_backends)
    can_vspipe_ov = bool(ep.vspipe and "ov_gpu" in ep.vsmlrt_backends)
    can_qsv_rife_ov = False
    can_vce_rife_ov = False
    can_qsvenc_zd = ("qsvenc" in sp.working_encoders) and ((not needs_interp) or can_qsv_rife_ov)
    can_vceenc_zd = ("vceenc" in sp.working_encoders) and ((not needs_interp) or can_vce_rife_ov or ep.vceenc_has_frc)

    bfrc_gpu = gpu if is_legacy_amd_bfrc_gpu(gpu) else None
    can_bfrc_dshow = (
        os.name == "nt"
        and bfrc_gpu is not None
        and ep.bfrc_dll is not None
        and bfrc_supports_rates(src_fps, out_fps)
    )

    upgrade_en = ""
    upgrade_ko = ""
    if gpu and gpu.vendor == "nvidia" and (needs_interp or needs_upscale) and "nvencc" not in sp.working_encoders:
        upgrade_en = "Tip: Run Install Engines to add NVEncC64 for 1-pass zero-disk GPU FrameGen + VSR."
        upgrade_ko = "팁: 엔진 자동 설치로 NVEncC64를 추가하면 임시 PNG 없는 단일 GPU 초고속 보간+VSR이 활성화됩니다."
    elif bfrc_gpu is not None and needs_interp and not can_bfrc_dshow:
        upgrade_en = "Tip: Run Install Engines to add Bluesky FRC NV12 + LAV Filters for real-time Polaris HW interpolation (24/30p -> 60p or x2). Other frame rates use the Vulkan AI route."
        upgrade_ko = "팁: 엔진 자동 설치로 Bluesky FRC NV12 + LAV Filters를 받으면 구형 AMD에서 실시간 60fps(또는 2배) 보간이 가능합니다. 그 외 프레임레이트는 Vulkan AI 경로를 씁니다."

    # Route 1: Direct Pass
    if not needs_interp and no_ai_upscale:
        codec, enc = _pick_codec_and_encoder(sp, strategy, codec_override, encoder_override)
        use_10 = use_10bit_req and (codec != "h264") and (enc in sp.tenbit_encoders)
        use_uhq = _uhq_allowed(sp, enc, codec, gpu) and (strategy != "fast_hw")
        return AutoRouteDecision(
            route_id="direct_pass",
            route_label_en="Direct Single-Pass",
            route_label_ko="단일 패스 고속 변환",
            reason_en=f"No AI frames needed — direct {enc} encode with zero temp PNG overhead",
            reason_ko=f"AI 프레임 추출 불필요 — {enc} 단일 패스 직접 인코딩",
            upgrade_hint_en="",
            upgrade_hint_ko="",
            gpu_index=gpu_idx,
            encode_gpu_index=enc_gpu_idx,
            is_heterogeneous=(gpu_idx != enc_gpu_idx),
            encoder=enc,
            codec=codec,
            use_10bit=use_10,
            use_uhq=use_uhq,
            encoder_preset=enc_preset,
            interp_backend="off",
            upscale_backend="lanczos" if needs_upscale else "off",
            tile_size=tile_size,
            ncnn_threads=auto_threads,
            chunk_sec=chunk_sec,
            use_rife_uhd=use_uhd,
        )

    # Route 1.5: Legacy AMD BFRC
    allow_bfrc = (
        bfrc_supports_rates(src_fps, out_fps)
        and pipeline_override in {"auto", "zero_disk"}
        and can_bfrc_dshow
        and needs_interp
        and not want_gan_upscaler
    )
    if allow_bfrc:
        codec, enc = _pick_codec_and_encoder(sp, strategy, codec_override, encoder_override, ffmpeg_only=True)
        # FFmpeg AMF can be unavailable even when VCEEncC's 8-bit
        # Y4M input works. Keep a same-codec CPU fallback until the
        # worker validates the actual VCE device at the target rate.
        if (encoder_override=="auto" and strategy!="max_comp"
                and enc.startswith("lib") and ep.vceenc):
            for fmt, fallback in (("hevc","libx265"),("h264","libx264")):
                if (codec_override in ("auto",fmt) and fmt in ep.vceenc_codecs
                        and fallback in sp.working_encoders):
                    codec,enc=fmt,fallback
                    break
        use_10 = use_10bit_req and (codec != "h264") and (enc in sp.tenbit_encoders)
        is_het = (enc_gpu is not None and bfrc_gpu is not None and enc_gpu.index != bfrc_gpu.index and enc_gpu.encode_score > bfrc_gpu.encode_score)
        if is_het and enc_gpu is not None:
            r_lbl_en = f"Hybrid Multi-GPU (BFRC + {enc_gpu.vendor.upper()})"
            r_lbl_ko = f"이기종 병렬 (BFRC + {enc_gpu.vendor.upper()} 인코딩)"
            r_why_en = f"RX Polaris BFRC interpolation -> parallel {enc} ({codec.upper()}{' 10-bit' if use_10 else ''}) on {enc_gpu.name}"
            r_why_ko = f"구형 AMD BFRC 보간 -> {enc_gpu.name} ({enc} {codec.upper()}{' 10-bit' if use_10 else ''}) 병렬 인코딩"
        else:
            r_lbl_en = "AMD BFRC Hardware FRC"
            r_lbl_ko = "AMD BFRC 하드웨어 실시간 보간"
            r_why_en = f"Legacy AMD Fluid Motion (Bluesky FRC NV12) -> {enc}"
            r_why_ko = f"구형 AMD 전용 Fluid Motion (BFRC NV12) -> {enc}"

        return AutoRouteDecision(
            route_id="bfrc_dshow",
            route_label_en=r_lbl_en,
            route_label_ko=r_lbl_ko,
            reason_en=r_why_en,
            reason_ko=r_why_ko,
            upgrade_hint_en="",
            upgrade_hint_ko="",
            gpu_index=gpu_idx,
            encode_gpu_index=enc_gpu_idx,
            is_heterogeneous=is_het,
            encoder=enc,
            codec=codec,
            use_10bit=use_10,
            use_uhq=False,
            encoder_preset=enc_preset,
            interp_backend="bfrc_afm",
            upscale_backend="lanczos" if needs_upscale else "off",
            tile_size=tile_size,
            ncnn_threads=auto_threads,
            chunk_sec=chunk_sec,
            use_rife_uhd=use_uhd,
        )

    # Route 2: NVIDIA NVEncC64 Zero-Disk Single-GPU Pass
    allow_nv_zd = (
        pipeline_override in {"auto", "zero_disk"}
        and strategy != "max_comp"
        and (gpu is None or gpu.vendor == "nvidia")
        and "nvencc" in sp.working_encoders
        and not want_gan_upscaler
        and (strategy != "quality_ai" or want_vsr or want_anime4k)
        and not (needs_interp and not is_integer_2x and not ep.nvencc_has_fruc)
        and ((not needs_interp) or can_nvencc_fg)
        and ((not needs_upscale) or no_ai_upscale or can_nvencc_up)
        # Anime interpolation quality: chunk RIFE, not FRUC/FrameGen,
        # unless user explicitly chose fast_hw strategy.
        and not (content_type == "anime" and needs_interp and strategy != "fast_hw")
        and not (want_anime4k and not ep.nvencc_has_anime4k)
    )
    if allow_nv_zd and encoder_override in {"auto", "nvencc"}:
        codec, enc = _pick_codec_and_encoder(sp, strategy, codec_override, "nvencc", prefer_standalone="nvencc")
        use_10 = use_10bit_req and (codec != "h264") and (enc in sp.tenbit_encoders)
        # NVOF FRUC / NVVFX FrameGen are realtime optical-flow: fast but they warp
        # anime held frames and morph across scene cuts (the v1.3.0 quality drop
        # once the CAS fix let this pass succeed instead of RIFE fallback).
        # RIFE-OV (TensorRT/CUDA, same zero-disk pass) keeps the speed with
        # RIFE quality; use it for anime and for non-integer rates (24->60
        # cadence judder). Live-action integer 2x keeps FrameGen.
        can_rife_ov = can_nvencc_rife_ov
        if not needs_interp:
            ib = "off"
        elif can_rife_ov and (content_type == "anime" or not is_integer_2x or strategy == "quality_ai"):
            ib = "nvencc_rife_ov"
        elif ep.nvencc_has_framegen and is_integer_2x:
            ib = "nvvfx_framegen"
        elif ep.nvencc_has_fruc:
            ib = "nvencc_fruc"
        elif can_rife_ov:
            ib = "nvencc_rife_ov"
        elif ep.nvencc_has_framegen:
            ib = "nvvfx_framegen"
        else:
            ib = "off"
        if not needs_upscale or upscaler_override == "off":
            ub = "lanczos" if needs_upscale else "off"
        elif want_anime4k and ep.nvencc_has_anime4k:
            ub = "anime4k"
        elif content_type == "anime" and upscaler_override == "auto" and ep.nvencc_has_anime4k and not ep.nvencc_has_vsr:
            ub = "anime4k"
        elif ep.nvencc_has_vsr:
            ub = "ngx_vsr"
        else:
            ub = "anime4k" if ep.nvencc_has_anime4k else "lanczos"

        return AutoRouteDecision(
            route_id="nvencc_zero_disk",
            route_label_en="NVIDIA Zero-Disk GPU Pass",
            route_label_ko="NVIDIA 무디스크 단일 GPU 패스",
            reason_en=f"Fastest RTX path: {ib} + {ub} + {codec.upper()} inside NVEncC64 (0 disk PNGs)",
            reason_ko=f"RTX 최고속 경로: NVEncC64 단일 GPU 패스 ({ib} + {ub}, 임시 PNG 0개)",
            upgrade_hint_en="",
            upgrade_hint_ko="",
            gpu_index=gpu_idx,
            encode_gpu_index=gpu_idx,
            is_heterogeneous=False,
            encoder=enc,
            codec=codec,
            use_10bit=use_10,
            use_uhq=_uhq_allowed(sp, enc, codec, gpu) and (strategy != "fast_hw"),
            encoder_preset=enc_preset,
            interp_backend=ib,
            upscale_backend=ub,
            tile_size=tile_size,
            ncnn_threads=auto_threads,
            chunk_sec=chunk_sec,
            use_rife_uhd=use_uhd,
        )

    # Route 3: VapourSynth (vs-mlrt TensorRT / DirectML / OpenVINO) Zero-Disk Pipe
    vs_backend = ""
    if gpu and gpu.vendor == "nvidia" and can_vspipe_trt:
        vs_backend = "vsmlrt_trt"
    elif gpu and gpu.vendor == "intel" and can_vspipe_ov:
        vs_backend = "vsmlrt_ov"
    elif gpu and can_vspipe_dml:
        vs_backend = "vsmlrt_dml"

    vs_up = "lanczos" if needs_upscale else "off"
    scale_ratio = max(out_w / max(1, src_w), out_h / max(1, src_h))
    nv_pipe = (gpu is not None and gpu.vendor == "nvidia" and "nvencc" in sp.working_encoders
               and encoder_override in {"auto", "nvencc"} and strategy != "max_comp"
               and (codec_override == "auto" or codec_override in ep.nvencc_codecs))
    if needs_upscale and nv_pipe and want_anime4k and ep.nvencc_anime_shader and scale_ratio > 1.2:
        vs_up = "anime4k_shader"
    elif needs_upscale and nv_pipe and ep.nvencc_has_vsr and (
            want_vsr or (upscaler_override == "auto" and content_type == "live"
                         and gpu and gpu.priority_score >= 55)):
        # Live action: RTX VSR (fast, natural). Anime goes to
        # Real-ESRGAN below (quality first).
        vs_up = "ngx_vsr"
    elif needs_upscale and content_type == "anime":
        if upscaler_override in ep.vs_upscalers:
            vs_up = upscaler_override
        elif upscaler_override == "auto" and (strategy == "quality_ai" or (strategy != "fast_hw" and scale_ratio > 1.2)) \
                and gpu and gpu.priority_score >= 60:
            # Old/weak GPUs: AI upscale would crawl; Lanczos instead.
            # (Explicit user choice above still honored.)
            preferred = ("realcugan", "realesrgan") if strategy == "quality_ai" else ("realesrgan", "realcugan")
            vs_up = next((name for name in preferred if name in ep.vs_upscalers), vs_up)
    allow_vspipe = (
        pipeline_override in {"auto", "vspipe"}
        and bool(vs_backend)
        and out_fps / max(0.5, src_fps) >= 1.99999
        and needs_interp
        and (not want_gan_upscaler or vs_up == upscaler_override)
        and (not want_vsr or vs_up == "ngx_vsr")
        and (not want_anime4k or vs_up == "anime4k_shader")
    )
    if allow_vspipe:
        pref_sa = "nvencc" if vs_up in {"anime4k_shader", "ngx_vsr"} else None
        codec, enc = _pick_codec_and_encoder(sp, strategy, codec_override, encoder_override, prefer_standalone=pref_sa)
        use_10 = use_10bit_req and (codec != "h264") and (enc in sp.tenbit_encoders)
        use_uhq = _uhq_allowed(sp, enc, codec, gpu) and (strategy != "fast_hw")
        ub = vs_up
        return AutoRouteDecision(
            route_id="vspipe_pipe",
            route_label_en=f"Zero-Disk RAM Pipe ({vs_backend.upper()})",
            route_label_ko=f"무디스크 RAM 파이프 ({vs_backend.upper()})",
            reason_en=f"Direct vspipe {vs_backend} RIFE -> {enc} ({ub}) with zero temp PNG I/O",
            reason_ko=f"vspipe {vs_backend} RIFE -> {enc} ({ub}) RAM 직결 (임시 PNG 없음)",
            upgrade_hint_en="",
            upgrade_hint_ko="",
            gpu_index=gpu_idx,
            encode_gpu_index=enc_gpu_idx,
            is_heterogeneous=(gpu_idx != enc_gpu_idx),
            encoder=enc,
            codec=codec,
            use_10bit=use_10,
            use_uhq=use_uhq,
            encoder_preset=enc_preset,
            interp_backend=vs_backend,
            upscale_backend=ub,
            tile_size=tile_size,
            ncnn_threads=auto_threads,
            chunk_sec=chunk_sec,
            use_rife_uhd=use_uhd,
        )

    # Route 4: Intel QSVEncC64 Zero-Disk Single-GPU Pass
    allow_qsv_zd = (
        pipeline_override in {"auto", "zero_disk"}
        and strategy != "max_comp"
        and gpu is not None
        and gpu.vendor == "intel"
        and can_qsvenc_zd
        and not want_gan_upscaler
        and encoder_override in {"auto", "qsvenc"}
        and (strategy != "quality_ai" or not needs_upscale)
    )
    if allow_qsv_zd:
        codec, enc = _pick_codec_and_encoder(sp, strategy, codec_override, "qsvenc", prefer_standalone="qsvenc")
        use_10 = use_10bit_req and (codec != "h264") and (enc in sp.tenbit_encoders)
        ib = "qsv_rife_ov" if needs_interp else "off"
        ub = "anime4k" if (needs_upscale and content_type == "anime" and ep.qsvenc_has_anime4k and upscaler_override != "off") else ("lanczos" if needs_upscale else "off")
        return AutoRouteDecision(
            route_id="qsvenc_zero_disk",
            route_label_en="Intel QSV Zero-Disk Pass",
            route_label_ko="Intel QSV 무디스크 단일 패스",
            reason_en=f"Single-GPU Intel QSVEncC64 ({ib} + {ub} + {codec.upper()}, 0 disk PNGs)",
            reason_ko=f"인텔 GPU 단일 패스 QSVEncC64 ({ib} + {ub}, 임시 PNG 없음)",
            upgrade_hint_en="",
            upgrade_hint_ko="",
            gpu_index=gpu_idx,
            encode_gpu_index=gpu_idx,
            is_heterogeneous=False,
            encoder=enc,
            codec=codec,
            use_10bit=use_10,
            use_uhq=False,
            encoder_preset=enc_preset,
            interp_backend=ib,
            upscale_backend=ub,
            tile_size=tile_size,
            ncnn_threads=auto_threads,
            chunk_sec=chunk_sec,
            use_rife_uhd=use_uhd,
        )

    # Route 5: AMD VCEEncC64 Zero-Disk Single-GPU Pass
    allow_vce_zd = (
        pipeline_override in {"auto", "zero_disk"}
        and strategy != "max_comp"
        and gpu is not None
        and gpu.vendor == "amd"
        and can_vceenc_zd
        and not want_gan_upscaler
        and encoder_override in {"auto", "vceenc"}
        and (strategy != "quality_ai" or not needs_upscale)
    )
    if allow_vce_zd:
        codec, enc = _pick_codec_and_encoder(sp, strategy, codec_override, "vceenc", prefer_standalone="vceenc")
        use_10 = use_10bit_req and (codec != "h264") and (enc in sp.tenbit_encoders)
        ib = ("vce_rife_ov" if can_vce_rife_ov else "vce_frc") if needs_interp else "off"
        ub = "anime4k" if (needs_upscale and content_type == "anime" and ep.vceenc_has_anime4k and upscaler_override != "off") else ("lanczos" if needs_upscale else "off")
        return AutoRouteDecision(
            route_id="vceenc_zero_disk",
            route_label_en="AMD VCE Zero-Disk Pass",
            route_label_ko="AMD VCE 무디스크 단일 패스",
            reason_en=f"Single-GPU AMD VCEEncC64 ({ib} + {ub} + {codec.upper()}, 0 disk PNGs)",
            reason_ko=f"AMD GPU 단일 패스 VCEEncC64 ({ib} + {ub}, 임시 PNG 없음)",
            upgrade_hint_en="",
            upgrade_hint_ko="",
            gpu_index=gpu_idx,
            encode_gpu_index=gpu_idx,
            is_heterogeneous=False,
            encoder=enc,
            codec=codec,
            use_10bit=use_10,
            use_uhq=False,
            encoder_preset=enc_preset,
            interp_backend=ib,
            upscale_backend=ub,
            tile_size=tile_size,
            ncnn_threads=auto_threads,
            chunk_sec=chunk_sec,
            use_rife_uhd=use_uhd,
        )

    # Route 6: Universal Chunked Vulkan AI Pipeline
    pref_nvencc_hybrid = (
        "nvencc"
        if (
            gpu
            and gpu.vendor == "nvidia"
            and ep.nvencc_has_vsr
            and needs_upscale
            and (want_vsr or (upscaler_override == "auto" and (content_type == "live" or strategy == "fast_hw")))
            and encoder_override in {"auto", "nvencc"}
        )
        else None
    )
    codec, enc = _pick_codec_and_encoder(sp, strategy, codec_override, encoder_override, prefer_standalone=pref_nvencc_hybrid)
    use_10 = use_10bit_req and (codec != "h264") and (enc in sp.tenbit_encoders)
    use_uhq = (enc in sp.uhq_encoders) and (strategy != "fast_hw")

    cpu_motion = needs_interp and (not ep.rife or not gpu)
    if cpu_motion:
        codec, enc = _pick_codec_and_encoder(sp, strategy, codec_override, encoder_override, ffmpeg_only=True)
        use_10 = use_10bit_req and codec != "h264" and enc in sp.tenbit_encoders
        use_uhq = _uhq_allowed(sp, enc, codec, gpu) and strategy != "fast_hw"
    ib = ("minterpolate" if cpu_motion else "rife_ncnn") if needs_interp else "off"
    if not gpu or not needs_upscale or upscaler_override == "off":
        ub = "lanczos" if needs_upscale else "off"
    elif (want_vsr or pref_nvencc_hybrid) and enc == "nvencc" and ep.nvencc_has_vsr:
        ub = "ngx_vsr"
    elif upscaler_override == "realesrgan" and ep.realesrgan:
        ub = "realesrgan"
    elif upscaler_override == "realcugan" and ep.realcugan:
        ub = "realcugan"
    elif ep.realesrgan:
        ub = "realesrgan"
    elif ep.realcugan:
        ub = "realcugan"
    else:
        ub = "lanczos"

    is_het = (gpu is not None and enc_gpu is not None and gpu.index != enc_gpu.index)
    gpu_tag = f"GPU[{gpu_idx}]"
    if gpu and gpu.vram_mb > 0:
        gpu_tag += f" {gpu.vram_mb // 1024}GB"

    reason_en = f"Vulkan AI ({ib} + {ub}) on {gpu_tag} -> {enc} | tile={tile_size} | pipe={pipeline_override} up={upscaler_override} strat={strategy} vs_src={ep.vs_source_plugin or 'none'} vs_be={sorted(ep.vsmlrt_backends)}"
    reason_ko = f"Vulkan AI ({ib} + {ub}, {gpu_tag}) -> {enc} | 타일={tile_size}"
    if is_het and enc_gpu is not None:
        reason_en = f"Hybrid Multi-GPU: AI on {gpu_tag} -> Encode ({enc}) on GPU[{enc_gpu.index}]"
        reason_ko = f"이기종 멀티 GPU: AI 연산({gpu_tag}) -> 인코딩({enc}, GPU[{enc_gpu.index}])"

    if cpu_motion:
        ub = "lanczos" if needs_upscale else "off"
        reason_en = f"CPU motion interpolation + Lanczos → {enc}"
        reason_ko = f"CPU 움직임 보간 + Lanczos → {enc}"
    return AutoRouteDecision(
        route_id="direct_pass" if cpu_motion else "ncnn_chunked",
        route_label_en="CPU Motion" if cpu_motion else "Hybrid Vulkan AI" if is_het else "Vulkan AI Chunked",
        route_label_ko="CPU 움직임 보간" if cpu_motion else "이기종 Vulkan AI" if is_het else "Vulkan 범용 AI 청크",
        reason_en=reason_en,
        reason_ko=reason_ko,
        upgrade_hint_en=upgrade_en,
        upgrade_hint_ko=upgrade_ko,
        gpu_index=gpu_idx,
        encode_gpu_index=enc_gpu_idx,
        is_heterogeneous=is_het,
        encoder=enc,
        codec=codec,
        use_10bit=use_10,
        use_uhq=use_uhq,
        encoder_preset=enc_preset,
        interp_backend=ib,
        upscale_backend=ub,
        tile_size=tile_size,
        ncnn_threads=auto_threads,
        chunk_sec=chunk_sec,
        use_rife_uhd=use_uhd,
    )


def choose_optimal_player_plan(
    sp: SystemProfile,
    content_type: str = "anime",
    gpu_override: int = -1,
) -> PlayerPlan:
    """Selects optimal real-time mpv + Anime4K GLSL + frame interpolation profile for this hardware."""
    gpu_idx = gpu_override if any(g.index == gpu_override for g in sp.gpus) else sp.best_gpu_index
    gpu = sp.get_gpu(gpu_idx)
    if gpu is None:
        return PlayerPlan(
            gpu_index=0,
            gpu_name="CPU Software",
            vo="gpu",
            gpu_api="d3d11",
            hwdec="no",
            shader_tier="off",
            interpolation=False,
            tscale="oversample",
            reason_en="No hardware GPU detected — lightweight CPU playback",
            reason_ko="하드웨어 GPU 미감지 — 저부하 CPU 재생 모드",
        )

    if gpu.priority_score >= 90:
        tier = "hq" if content_type == "anime" else "balanced"
        return PlayerPlan(
            gpu_index=gpu.index,
            gpu_name=gpu.name,
            vo="gpu-next",
            gpu_api="vulkan",
            hwdec="auto-safe",
            shader_tier=tier,
            interpolation=True,
            tscale="oversample",
            reason_en=f"High-tier GPU ({gpu.name}) — real-time Anime4K {tier.upper()} + display-resample interpolation",
            reason_ko=f"고성능 GPU ({gpu.name}) — 실시간 Anime4K {tier.upper()} + 부드러운 프레임 보간",
        )

    if gpu.priority_score >= 44:
        tier = "balanced" if content_type == "anime" else "fast"
        return PlayerPlan(
            gpu_index=gpu.index,
            gpu_name=gpu.name,
            vo="gpu-next",
            gpu_api="vulkan",
            hwdec="auto-safe",
            shader_tier=tier,
            interpolation=True,
            tscale="oversample",
            reason_en=f"Mid/Legacy GPU ({gpu.name}) — real-time Anime4K {tier.upper()} + smooth interpolation",
            reason_ko=f"중급/구형 GPU ({gpu.name}) — 실시간 Anime4K {tier.upper()} + 프레임 보간",
        )

    return PlayerPlan(
        gpu_index=gpu.index,
        gpu_name=gpu.name,
        vo="gpu",
        gpu_api="d3d11",
        hwdec="auto-safe",
        shader_tier="fast" if content_type == "anime" else "off",
        interpolation=False,
        tscale="oversample",
        reason_en=f"Low-power iGPU ({gpu.name}) — fast shader mode for drop-free playback",
        reason_ko=f"저전력 내장 GPU ({gpu.name}) — 프레임 드롭 방지 경량 셰이더 모드",
    )
