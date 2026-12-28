"""Burned-in subtitle extraction + removal (build 120).

Pipeline: sample the subtitle band at 2 fps, OCR each sample, group
consecutive identical texts into segments (timing from OCR comparison,
not frame diff -- scene cuts/motion false-trigger diff detection),
write an SRT, then inpaint the OCR boxes per frame.

Language: user-selected in settings (auto/en/ko/ja/zh). OCR engine is
RapidOCR (ONNX) when available; its bundled model is Chinese+English.
Korean/Japanese need their recognition models: RapidOCR accepts
rec_model_path, so per-language model files can be dropped into
app/bin/ocr/<lang>_rec.onnx and are picked up automatically. Without a
model for the selected language we still run detection+removal and log
that OCR text may be inaccurate.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

LANGS = ("auto", "en", "ko", "ja", "zh")

# PP-OCRv5 recognition models (Apache-2.0, RapidAI/RapidOCR on
# ModelScope). ja/zh are covered by RapidOCR's bundled ch model.
_MODEL_BASE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.4.0"
_MODELS = {
    "ko": ("korean_PP-OCRv5_rec_mobile_infer.onnx",
           f"{_MODEL_BASE}/onnx/PP-OCRv5/rec/korean_PP-OCRv5_rec_mobile_infer.onnx",
           "ppocrv5_korean_dict.txt",
           f"{_MODEL_BASE}/paddle/PP-OCRv5/rec/korean_PP-OCRv5_rec_mobile_infer/ppocrv5_korean_dict.txt"),
    "en": ("en_PP-OCRv5_rec_mobile_infer.onnx",
           f"{_MODEL_BASE}/onnx/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile_infer.onnx",
           "ppocrv5_en_dict.txt",
           f"{_MODEL_BASE}/paddle/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile_infer/ppocrv5_en_dict.txt"),
}


def ensure_model(lang: str, app_dir, log):
    """Download the language OCR model+dict into app/bin/ocr once.

    Returns (model_path, dict_path) or (None, None). Resume-safe via
    .part files; a failed download falls back to the bundled model.
    """
    if lang not in _MODELS or not app_dir:
        return None, None
    import urllib.request
    model_name, model_url, dict_name, dict_url = _MODELS[lang]
    folder = Path(app_dir) / "bin" / "ocr"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, url in ((model_name, model_url), (dict_name, dict_url)):
        dest = folder / name
        if not dest.is_file() or dest.stat().st_size == 0:
            part = dest.with_suffix(dest.suffix + ".part")
            try:
                log(f"[Subtitle] downloading OCR model {name}")
                urllib.request.urlretrieve(url, part)
                part.replace(dest)
            except Exception as exc:
                log(f"[Subtitle] OCR model download failed ({exc}); using bundled model")
                return None, None
        paths.append(dest)
    return paths[0], paths[1]


def ensure_deps(app_dir, log) -> bool:
    """Auto-install OCR deps into app/bin/pydeps on first use.

    The user never sees this: import check, pip --target install with
    the portable Python shipped for vs-mlrt (or the dev interpreter),
    then sys.path injection. Returns True when cv2+rapidocr import.
    """
    import sys
    deps = Path(app_dir) / "bin" / "pydeps" if app_dir else None
    if deps and str(deps) not in sys.path:
        sys.path.insert(0, str(deps))
    try:
        import cv2  # noqa: F401
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except ImportError:
        pass
    if not deps:
        return False
    deps.mkdir(parents=True, exist_ok=True)
    python = None
    for cand in Path(app_dir).rglob("python.exe"):
        python = cand
        break
    if python is None and not getattr(sys, "frozen", False):
        python = Path(sys.executable)
    if python is None:
        log("[Subtitle] no Python available for OCR deps; skipped")
        return False
    log("[Subtitle] installing OCR components (one time)")
    proc = subprocess.run(
        [str(python), "-m", "pip", "install", "--quiet", "--target", str(deps),
         "rapidocr-onnxruntime", "opencv-python-headless",
         "onnxruntime-directml"],
        capture_output=True, text=True, timeout=1800)
    if proc.returncode:
        log(f"[Subtitle] OCR deps install failed: {proc.stderr[-300:]}")
        return False
    try:
        import cv2  # noqa: F401
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except ImportError as exc:
        log(f"[Subtitle] OCR deps still unavailable ({exc})")
        return False


def _ocr_engine(lang: str, app_dir: Path | None, log):
    if not ensure_deps(app_dir, log):
        return None
    from rapidocr_onnxruntime import RapidOCR
    kwargs = {}
    model, keys = ensure_model(lang, app_dir, log)
    if model:
        kwargs["rec_model_path"] = str(model)
        if keys:
            kwargs["rec_keys_path"] = str(keys)
    try:
        return RapidOCR(**kwargs)
    except Exception as exc:  # model load failure must not kill the job
        log(f"[Subtitle] OCR engine failed ({exc}); subtitle removal skipped")
        return None


def extract_segments(video: Path, lang: str, app_dir, log, cancelled=lambda: False):
    """Return [(start_s, end_s, text, boxes)] from band OCR at 2 fps."""
    if not ensure_deps(app_dir, log):
        return None
    import cv2
    eng = _ocr_engine(lang, app_dir, log)
    if eng is None:
        return None
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    band_top = int(height * 0.74)
    # 1 sample/sec + band-diff gate: a 3-hour film is 10,800 samples,
    # but OCR only runs when the subtitle band actually changed.
    step = max(1, int(fps))
    segments = []
    current = None  # [start, last_seen, text, boxes]
    prev_gray = None
    idx = 0
    while not cancelled():
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            band = frame[band_top:]
            gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None and float((cv2.absdiff(gray, prev_gray) > 40).mean()) < 0.002:
                if current:
                    current[1] = idx / fps
                idx += 1
                continue
            prev_gray = gray
            res, _ = eng(band)
            lines = [(r[1].strip(), r[0]) for r in (res or []) if r[2] > 0.6 and r[1].strip()]
            text = " ".join(t for t, _ in lines)
            t = idx / fps
            norm = lambda x: "".join(c for c in x.lower() if c.isalnum())
            if text and current and norm(current[2]) == norm(text):
                current[1] = t
                current[3] = [b for _, b in lines]
            else:
                if current:
                    segments.append(tuple(current))
                current = [t, t, text, [b for _, b in lines]] if text else None
        idx += 1
    cap.release()
    if current:
        segments.append(tuple(current))
    # end = last seen + sample interval; then tidy timing: merge
    # fragments of the same line, enforce a readable minimum duration,
    # and extend each end toward the next start (max +1.5s) so lines
    # do not vanish before they can be read.
    raw = [(a, b + step / fps, text, boxes) for a, b, text, boxes in segments]
    norm = lambda x: "".join(c for c in x.lower() if c.isalnum())
    merged = []
    for seg in raw:
        if merged and norm(merged[-1][2]) == norm(seg[2]) and seg[0] - merged[-1][1] < 1.0:
            a, _b, text, _x = merged[-1]
            merged[-1] = (a, seg[1], text, seg[3])
        else:
            merged.append(seg)
    out = []
    for i, (a, b, text, boxes) in enumerate(merged):
        nxt = merged[i + 1][0] if i + 1 < len(merged) else b + 1.5
        b = min(max(b, a + 0.8), nxt - 0.08) if nxt - 0.08 > a else b
        b = min(b + 0.4, nxt - 0.08) if nxt - 0.08 > b else b
        out.append((a, max(b, a + 0.4), text, boxes))
    log(f"[Subtitle] {len(out)} segments extracted (lang={lang})")
    return out


def write_srt(segments, path: Path) -> Path:
    def ts(s):
        h, rem = divmod(s, 3600); m, sec = divmod(rem, 60)
        return f"{int(h):02d}:{int(m):02d}:{sec:06.3f}".replace(".", ",")
    lines = []
    for i, (a, b, text, _boxes) in enumerate(segments, 1):
        lines += [str(i), f"{ts(a)} --> {ts(b)}", text, ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def remove_subtitles(video: Path, segments, out_path: Path, ffmpeg: Path, log, srt_path: Path | None = None,
                     cancelled=lambda: False, encoder: str = "libx264") -> Path | None:
    """Inpaint OCR boxes per frame; audio copied from the original."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    band_top = int(height * 0.74)
    cmd = [str(ffmpeg), "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
           "-framerate", str(fps), "-i", "-", "-i", str(video)]
    if srt_path and Path(srt_path).is_file():
        # Soft-mux the extracted/translated SRT so downstream remux
        # steps (which map subtitle streams from the source) carry it
        # into the final file in one pass.
        cmd += ["-i", str(srt_path), "-map", "0:v", "-map", "1:a?", "-map", "2:s",
                "-c:s", "mov_text" if out_path.suffix.lower() == ".mp4" else "srt"]
    else:
        cmd += ["-map", "0:v", "-map", "1:a?"]
    # Quality-based intermediate: the downstream quality race measures
    # routes FROM this file, so it must not be the bottleneck. A fixed
    # CQ keeps quality constant regardless of source bitrate (a 1.5x
    # source-bitrate rule under-serves low-bitrate sources and wastes
    # space on high-bitrate ones). Size is whatever CQ needs.
    log("[Subtitle] intermediate encode: constant quality (CQ16)")
    if encoder == "libx264":
        cmd += ["-c:v", "libx264", "-crf", "16", "-preset", "veryfast"]
    elif "nvenc" in encoder:
        cmd += ["-c:v", encoder, "-cq", "16", "-preset", "p5", "-rc", "vbr",
                "-b:v", "0"]
    elif "qsv" in encoder:
        cmd += ["-c:v", encoder, "-global_quality", "16"]
    else:
        cmd += ["-c:v", encoder, "-quality", "quality", "-rc", "cqp",
                "-qp_i", "16", "-qp_p", "16", "-qp_b", "16"]
    cmd += ["-c:a", "copy", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    idx = 0
    try:
        while not cancelled():
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            boxes = [b for a, e, _txt, bs in segments if a <= t < e for b in bs]
            if boxes:
                band = frame[band_top:]
                mask = np.zeros(band.shape[:2], np.uint8)
                for box in boxes:
                    cv2.fillPoly(mask, [np.array(box, np.int32)], 255)
                mask = cv2.dilate(mask, np.ones((11, 11), np.uint8))
                frame[band_top:] = cv2.inpaint(band, mask, 9, cv2.INPAINT_TELEA)
            proc.stdin.write(frame.tobytes())
            idx += 1
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        proc.wait()
    if cancelled() or proc.returncode or not out_path.is_file():
        log("[Subtitle] removal encode failed; keeping original")
        return None
    log(f"[Subtitle] cleaned video written ({idx} frames)")
    return out_path


# --- AI correction via local Ollama -------------------------------------
# Subtitle correction needs no large model: pick the smallest installed
# multilingual model that fits, else pull a light default. Timing is
# never touched; only text is replaced, segment count must match.

_OLLAMA = "http://127.0.0.1:11434"
_PREFERRED = ("qwen3.5:4b", "qwen3:4b", "qwen2.5:3b", "gemma3:4b",
              "llama3.2:3b", "qwen3.5:2b", "gemma3:1b")


def _ollama_json(path, payload=None, timeout=10):
    import json
    import urllib.request
    req = urllib.request.Request(
        _OLLAMA + path,
        data=json.dumps(payload).encode() if payload else None,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _ensure_ollama(log) -> bool:
    """Start Ollama if installed; silently install it if not (Windows)."""
    import shutil
    import time
    try:
        _ollama_json("/api/tags", timeout=3)
        return True
    except Exception:
        pass
    exe = shutil.which("ollama")
    if not exe:
        import os
        cand = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        exe = str(cand) if cand.is_file() else None
    if not exe:
        try:
            import tempfile
            import urllib.request
            setup = Path(tempfile.gettempdir()) / "OllamaSetup.exe"
            log("[Subtitle] installing Ollama (one time)")
            urllib.request.urlretrieve("https://ollama.com/download/OllamaSetup.exe", setup)
            subprocess.run([str(setup), "/VERYSILENT", "/NORESTART"],
                           timeout=900, check=True)
            exe = shutil.which("ollama")
        except Exception as exc:
            log(f"[Subtitle] Ollama install failed ({exc}); AI correction skipped")
            return False
    if exe:
        try:
            subprocess.Popen([exe, "serve"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            pass
    for _ in range(30):
        try:
            _ollama_json("/api/tags", timeout=3)
            return True
        except Exception:
            time.sleep(1)
    log("[Subtitle] Ollama did not start; AI correction skipped")
    return False


def pick_ollama_model(log, vram_gb: float = 0.0):
    if not _ensure_ollama(log):
        return None
    try:
        models = [m["name"] for m in _ollama_json("/api/tags").get("models", [])]
    except Exception:
        log("[Subtitle] Ollama not reachable; AI correction skipped")
        return None
    for pref in _PREFERRED:
        for name in models:
            if name.startswith(pref.split(":")[0]) and pref.split(":")[1] in name:
                log(f"[Subtitle] AI correction model: {name}")
                return name
    if models:
        log(f"[Subtitle] AI correction model: {models[0]} (installed)")
        return models[0]
    # Nothing installed: pull a light multilingual default sized to VRAM.
    target = "qwen3.5:4b" if vram_gb >= 6 else "qwen3.5:2b"
    try:
        log(f"[Subtitle] pulling Ollama model {target} (one time)")
        _ollama_json("/api/pull", {"name": target, "stream": False}, timeout=1800)
        return target
    except Exception as exc:
        log(f"[Subtitle] Ollama pull failed ({exc}); AI correction skipped")
        return None


def ai_correct(segments, lang: str, log, vram_gb: float = 0.0, translate_to: str = ""):
    """Fix OCR errors / merge duplicate fragments via local Ollama.

    Returns corrected segments, or the originals on any failure.
    """
    if not segments:
        return segments
    model = pick_ollama_model(log, vram_gb)
    if not model:
        return segments
    if len(segments) > 60:
        out = []
        for i in range(0, len(segments), 50):
            out.extend(ai_correct(segments[i:i+50], lang, log, vram_gb, translate_to))
        return out
    numbered = "\n".join(f"{i+1}. {text}" for i, (_a, _b, text, _x) in enumerate(segments))
    lang_names = {"ko": "Korean", "en": "English", "ja": "Japanese", "zh": "Chinese"}
    if translate_to in lang_names:
        task = (f"correct OCR errors and translate the dialogue into "
                f"{lang_names[translate_to]}. The lines are consecutive "
                "dialogue; use neighboring lines as context so pronouns, "
                "honorifics and tone stay consistent")
    else:
        task = "correct OCR errors and keep the original language"
    prompt = (
        f"You {task} in video subtitles. Rules: do not invent dialogue; "
        "keep the same number of lines and the same numbering; output only "
        f"the numbered lines.\n\n{numbered}")
    try:
        resp = _ollama_json("/api/generate",
                            {"model": model, "prompt": prompt, "stream": False,
                             "options": {"temperature": 0}}, timeout=600)
        lines = {}
        for line in resp.get("response", "").splitlines():
            head, sep, rest = line.partition(".")
            if sep and head.strip().isdigit() and rest.strip():
                lines[int(head.strip())] = rest.strip()
        if len(lines) != len(segments):
            log(f"[Subtitle] AI correction returned {len(lines)}/{len(segments)} "
                "lines; keeping OCR text")
            return segments
        out = [(a, b, lines[i + 1], boxes)
               for i, (a, b, _t, boxes) in enumerate(segments)]
        log(f"[Subtitle] AI correction applied ({model})" + (f", translated to {translate_to}" if translate_to else ""))
        return out
    except Exception as exc:
        log(f"[Subtitle] AI correction failed ({exc}); keeping OCR text")
        return segments
