"""Bounded media probes shared by the encoder and mpv."""
import hashlib
import os
import subprocess
import time
from pathlib import Path
from fractions import Fraction
from dataclasses import dataclass, replace
from statistics import median

from celscale_hw_advisor import CREATE_NO_WINDOW

VS_RIFE_VERSION = "4.9"


def player_script(vsdir, fps, backend, marker=None, temporal=False):
    from celscale_temporal import filter_script
    recovery = "clip=src\n"+filter_script(backend, VS_RIFE_VERSION)+"src=clip" if temporal else ""
    ratio = Fraction(fps).limit_denominator(1001)
    plugins = []
    for name in ("akarin.dll", "MiscFilters.dll"):
        dll = next((p for p in vsdir.rglob(name) if "win32" not in str(p) and "x86" not in str(p)), None)
        if dll:
            plugins.append(f"core.std.LoadPlugin({str(dll)!r})")
    return f"""import vapoursynth as vs
from vsmlrt import RIFE, RIFEModel, BackendV2
import time
core = vs.core
{chr(10).join(plugins)}
src = core.std.AssumeFPS(video_in, fpsnum={ratio.numerator}, fpsden={ratio.denominator})
if hasattr(core, 'misc'):
    src = core.misc.SCDetect(src, threshold=0.15)
{recovery}
w, h = src.width, src.height
pw, ph = (-w)%32, (-h)%32
clip = core.resize.Bicubic(src, format=vs.RGBH, matrix_in_s='709')
clip = core.resize.Point(clip, w+pw, h+ph, src_width=w+pw, src_height=h+ph)
clip = RIFE(clip, multi=2, model=RIFEModel.v{VS_RIFE_VERSION.replace('.', '_')}, backend={backend})
clip = core.std.Crop(clip, right=pw, bottom=ph)
clip = core.resize.Bicubic(clip, format=src.format.id, matrix_s='709')
clip = core.std.AssumeFPS(clip, fpsnum={2*ratio.numerator}, fpsden={ratio.denominator})
marker = {str(marker) if marker else None!r}
if marker:
    def stamp(n, f):
        if n in (10, 58):
            with open(marker, 'a') as out:
                print(n, time.perf_counter(), file=out)
        return f
    clip = core.std.ModifyFrame(clip, clips=clip, selector=stamp)
clip.set_output()
"""

@dataclass(frozen=True)
class Scene:
    kind: str
    flat: float
    edges: float
    motion: float
    grain: float
    pos: float


def analyze(ffmpeg, path, duration, cancelled=lambda: False):
    if not ffmpeg:
        return None
    samples = []
    width, height = 320, 180
    length = width * height
    for pos in ((0.17, 0.46, 0.78) if duration > 2 else (0.0,)):
        if cancelled():
            return None
        cmd = [str(ffmpeg), "-nostdin", "-v", "error", "-ss", str(pos*duration),
               "-i", str(path), "-map", "0:V:0", "-frames:v", "4",
               "-vf", "scale=320:180:flags=area,format=gray", "-f", "rawvideo", "-"]
        try:
            raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=5,
                                          creationflags=CREATE_NO_WINDOW)
        except (OSError, subprocess.SubprocessError):
            continue
        if len(raw) < 4*length:
            continue
        flat = edges = grain = motion = count = 0
        for y in range(8, height-8, 2):
            for x in range(8, width-8, 2):
                i = y*width+x
                v = raw[i]
                neighbors = (raw[i-1], raw[i+1], raw[i-width], raw[i+width])
                spread = max(neighbors)-min(neighbors)
                count += 1
                flat += spread <= 3
                edges += spread >= 30
                grain += spread <= 10 and abs(4*v-sum(neighbors)) > 12
                motion += abs(v-raw[i+3*length]) > 8
        if edges >= 10:
            samples.append([n/count for n in (flat, edges, motion, grain)] + [pos])
    if not samples:
        return None
    flat, edges, motion, grain = [median(col) for col in list(zip(*samples))[:4]]
    pos = max(samples, key=lambda a: min(a[2],.25)+2*a[1]-(.5 if a[2]>.65 else 0))[4]
    kind = "anime" if flat >= .51 and grain < .045 else "live"
    return Scene(kind, flat, edges, motion, grain, pos)


def auto_look(s, scene, upscaler, bpp):
    if (not s.auto_filters or s.sharpen_mode != "off" or s.denoise_level != "off"
            or (s.brightness, s.contrast, s.gamma, s.saturation) != (0, 1, 1, 1)):
        return s
    if scene.grain > .023 and (bpp < .055 or scene.grain > .05):
        return replace(s, denoise_level="light")
    if upscaler == "lanczos" and scene.edges < .125 and scene.grain < .015:
        return replace(s, sharpen_mode="cas", sharpen_amt=.16 if scene.kind=="anime" else .09)
    return s


def engine_cache(app_dir, alternate=False):
    import tempfile
    roots = [Path(app_dir)/"trt-cache", Path(os.getenv("LOCALAPPDATA") or tempfile.gettempdir())/"CelScale"/"trt-cache",
             Path(tempfile.gettempdir())/"CelScale"/"trt-cache"]
    for folder in roots[int(alternate):]:
        try:
            folder.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=folder):
                pass
            return folder.resolve()
        except OSError:
            continue
    raise PermissionError("No writable TensorRT cache directory")


def vs_providers(hw, gpu_idx, app_dir):
    gpu = next((g for g in hw.gpus if g.index == gpu_idx), None)
    if not gpu:
        return
    backends = hw.engines.vsmlrt_backends
    if gpu.vendor == "nvidia" and "trt" in backends:
        dev = [g.index for g in hw.gpus if g.vendor == "nvidia"].index(gpu_idx)
        folder = str(engine_cache(app_dir))
        yield "TensorRT", f"BackendV2.TRT(fp16=True, device_id={dev}, engine_folder={folder!r})"
    if gpu.vendor == "intel" and "ov_gpu" in backends:
        yield "OpenVINO", "BackendV2.OV_GPU(fp16=True)"
    if "ort_dml" in backends:
        yield "DirectML", f"BackendV2.ORT_DML(fp16=True, device_id={gpu_idx})"
    if "ncnn_vk" in backends and hw.vulkan_order_verified:
        yield "NCNN Vulkan", f"BackendV2.NCNN_VK(fp16=True, device_id={gpu_idx})"


def mpv_filter(path, temporal=False):
    name = path.resolve().as_posix()
    return f"--vf=@cs_rife:vapoursynth=file=%{len(name.encode('utf8'))}%{name}:buffered-frames={24 if temporal else 8}:concurrent-frames=2"


def mpv_env(vsdir):
    return dict(os.environ, PATH=str(vsdir)+os.pathsep+os.environ.get("PATH", ""))


def realtime_probe(hw, gpu, app_dir, src, fps, hz, cancelled=lambda: False, extra_filters=(), temporal=False):
    ep = hw.engines
    if not ep.vspipe or not ep.mpv_exe or not (1 < fps and 2*fps <= hz*1.015):
        return None
    vsdir = ep.vspipe.parent.resolve()
    for label, backend in vs_providers(hw, gpu, app_dir):
        if cancelled():
            break
        import tempfile
        try:
            code = player_script(vsdir, fps, backend, temporal=temporal)
            script = app_dir / ("rife_" + hashlib.sha256(code.encode()).hexdigest()[:16] + ".vpy")
            with tempfile.TemporaryDirectory(dir=app_dir) as tmp:
                stamp = Path(tmp)/"times"
                trial = Path(tmp)/"probe.vpy"
                trial.write_text(player_script(vsdir, fps, backend, stamp, temporal), encoding="utf8")
                cmd = [str(ep.mpv_exe), "--no-config", "--vo=null", "--ao=null", "--no-audio",
                       "--no-sub", "--idle=no", "--untimed", "--hwdec=no", "--frames=66", mpv_filter(trial, temporal), *extra_filters, str(src.resolve())]
                with subprocess.Popen(cmd, env=mpv_env(vsdir), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW) as proc:
                    deadline = time.monotonic()+180
                    while proc.poll() is None:
                        if cancelled() or time.monotonic()>deadline:
                            proc.kill()
                            return None
                        time.sleep(.06)
                if proc.returncode or not stamp.exists():
                    continue
                times = dict(line.split() for line in stamp.read_text().splitlines())
                elapsed = float(times["58"])-float(times["10"])
                if elapsed <= 0:
                    continue
                speed = 48/elapsed
                if speed >= 2*fps*1.20:
                    if not script.exists() or script.read_text(encoding="utf8") != code:
                        script.write_text(code, encoding="utf8")
                    return mpv_filter(script, temporal), mpv_env(vsdir), ("Temporal + " if temporal else "") + f"RIFE v{VS_RIFE_VERSION} {label} 2x ({speed:.1f} fps test)"
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            continue
    return None

def route_score(route, scene, scale, speed, tenbit):
    """Quality priors expressed as tolerable time ratios, not measured fidelity."""
    import math
    score = math.log2(speed) + (.22 if tenbit else 0)
    if "rife" in route.interp_backend or route.interp_backend.startswith("vsmlrt"):
        score += (1.15 if scene.kind == "anime" else .42) + min(scene.motion, .45)
    if route.upscale_backend in {"realesrgan", "realcugan"}:
        score += min(1.2, (scale-1)*.7) + (.36 if scene.edges < .09 else -.15)
        if scene.flat > .85 and scene.edges < .035:
            score -= .65
        if route.upscale_backend == "realcugan" and scene.grain > .025:
            score += .2
    return score
