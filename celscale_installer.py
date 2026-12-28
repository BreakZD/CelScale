from __future__ import annotations
import re
import sys

import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
import webbrowser
import zipfile
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, QThread, Signal

from celscale_hw_advisor import (
    EngineInventory,
    SystemProfile,
    discover_engine_inventory,
    detect_gpu_devices,
    is_legacy_amd_bfrc_gpu,
    probe_cmd,
)
from celscale_i18n import APP_VERSION

OFFICIAL_7ZR_URL = "https://www.7-zip.org/a/7zr.exe"
OFFICIAL_REALESRGAN_WIN_ZIP = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip"
)
BFRC_PAGE_URL = "https://bluesky-soft.com/en/BlueskyFRC.html"
ANIME4K_FALLBACK_ZIP = "https://github.com/bloc97/Anime4K/releases/download/v4.0.1/Anime4K_v4.0.zip"


def _safe_extract_zip(zf: zipfile.ZipFile, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    dest_r = dest.resolve()
    for member in zf.infolist():
        target = (dest_r / member.filename).resolve()
        if target != dest_r and dest_r not in target.parents:
            raise ValueError(f"unsafe path in archive: {member.filename}")
    zf.extractall(dest_r)


def get_missing_recommended_engines(
    hw: Optional[SystemProfile],
    bin_dir: Path,
    app_dir: Path,
    ep_override: Optional[EngineInventory] = None,
) -> list[str]:
    ep = ep_override if ep_override is not None else (
        hw.engines if hw is not None else discover_engine_inventory(bin_dir, app_dir)
    )
    gpus = hw.gpus if (hw and hw.gpus) else []
    vendors = {g.vendor for g in gpus if g.vendor != "unknown"}
    top_gpu = hw.get_gpu(hw.best_gpu_index) if hw else None
    needs_bfrc = is_legacy_amd_bfrc_gpu(top_gpu)

    missing: list[str] = []
    if not (ep.ffmpeg and ep.ffprobe):
        missing.append("ffmpeg")
    if vendors and not ep.rife:
        missing.append("rife")
    if vendors and not ep.realesrgan:
        missing.append("realesrgan")
    if vendors and not ep.realcugan:
        missing.append("realcugan")
    if not ep.mpv_exe:
        missing.append("mpv")
    if not ep.anime4k_dir:
        missing.append("anime4k")
    if "nvidia" in vendors and not ep.nvencc:
        missing.append("nvencc")
    # RIFE-OV only where it will actually run: modern NVIDIA (Turing+),
    # Intel Arc, AMD RDNA2+. Legacy AMD (BFRC route) / Pascal / UHD get
    # nothing here — the ONNX DLL package is ~1.8GB of dead weight there.
    rife_ov_tiers = {
        "NVIDIA_TURING", "NVIDIA_AMPERE", "NVIDIA_ADA", "NVIDIA_BLACKWELL",
        "INTEL_ARC_IGPU", "INTEL_ACM_ARC", "INTEL_BMG_ARC",
        "AMD_RDNA2_DGPU", "AMD_RDNA3_DGPU",
        "AMD_RDNA3_IGPU", "AMD_RDNA4",
    }
    # vs-mlrt TensorRT replaces RIFE-OV (disabled 2026-12-25).
    # Component-wise health, not one proxy: akarin is optional (fractional
    # rates/temporal only) and must not trigger a full reinstall — that
    # was the build 48-64 reinstall loop returning through akarin. The
    # RIFE model and vsmlrt.py are required, so a deleted model is no
    # longer misread as a complete install.
    vs_root = ep.vspipe.parent if ep.vspipe else None
    ffms2_ok = bool(vs_root and any(vs_root.rglob("*ffms2*.dll")))
    vsmlrt_py_ok = bool(vs_root and (vs_root / "vsmlrt.py").is_file())
    rife_model_ok = bool(vs_root and any((vs_root / "vs-plugins" / "models").rglob("*rife*.onnx")))
    if any(g.arch_tier in rife_ov_tiers and g.vendor == "nvidia" for g in gpus) and not (
            ep.vspipe and "trt" in ep.vsmlrt_backends and ffms2_ok and vsmlrt_py_ok and rife_model_ok):
        missing.append("vsmlrt")
    if "intel" in vendors and not ep.qsvenc:
        missing.append("qsvenc")
    if "amd" in vendors and not ep.vceenc:
        missing.append("vceenc")
    if needs_bfrc and not ep.bfrc_dll:
        missing.append("bfrc")
    if needs_bfrc and not (ep.lav_splitter_ax and ep.lav_video_ax):
        missing.append("lav")
    if needs_bfrc and not ep.mpc_hc_exe:
        missing.append("mpc_hc")
    return missing


def register_com_dll(dll_path: Path) -> bool:
    if os.name != "nt" or not dll_path.is_file():
        return False
    rc, _ = probe_cmd(["regsvr32.exe", "/s", str(dll_path)], timeout=15)
    if rc == 0:
        return True
    ps_path = str(dll_path).replace("'", "''")
    ps_cmd = (
        f"$p = Start-Process -FilePath 'regsvr32.exe' -ArgumentList '/s', '\"{ps_path}\"' "
        "-Verb RunAs -PassThru -Wait; exit $p.ExitCode"
    )
    rc2, _ = probe_cmd(["powershell", "-NoProfile", "-Command", ps_cmd], timeout=60)
    return rc2 == 0


# Back-compat alias (studio drop handler may import the old name)
register_bfrc_dll = register_com_dll


def detect_archive_type(path: Path) -> str:
    try:
        with path.open("rb") as f:
            sig = f.read(8)
        if sig.startswith(b"PK\x03\x04"):
            return "zip"
        if sig.startswith(b"7z\xbc\xaf\x27\x1c"):
            return "7z"
    except OSError:
        pass
    return "other"


def _bfrc_archive_members(archive_path: Path, kind: str) -> Optional[list[str]]:
    """Member names of a BFRC archive, or None when unreadable/unsafe.

    Checked before anything is extracted, registered or executed: a file
    that merely has 'bfrc' in its name must not reach regsvr32.
    """
    try:
        if kind == "zip":
            with zipfile.ZipFile(archive_path) as zf:
                infos = zf.infolist()
                if len(infos) > 500 or sum(i.file_size for i in infos) > 200 * 1024 * 1024:
                    return None
                if zf.testzip() is not None:
                    return None
                return [i.filename for i in infos]
        if kind == "7z":
            tar_exe = shutil.which("tar.exe") or (r"C:\Windows\System32\tar.exe" if os.name == "nt" else None)
            if not tar_exe or not Path(tar_exe).is_file():
                return None
            rc, out = probe_cmd([str(tar_exe), "-tf", str(archive_path)], timeout=60)
            if rc != 0:
                return None
            names = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if len(names) > 500:
                return None
            for name in names:
                parts = Path(name.replace("\\", "/")).parts
                if name.startswith(("/", "\\")) or ".." in parts or ":" in parts[0]:
                    return None
            return names
    except Exception:
        return None
    return None


def install_bfrc_from_archive(archive_path: Path, bin_dir: Path) -> tuple[bool, str]:
    """Install a user-downloaded BlueskyFRC_*.zip into app\\bin\\bfrc.

    The archive is verified (contents must actually be BFRC) and extracted
    to a staging folder first; the live folder is swapped only after the
    DLL and Util are confirmed, so a wrong or partial ZIP cannot pollute
    an existing install or leave a stale DLL behind to fake success.
    """
    if not archive_path.is_file():
        return False, f"File not found: {archive_path}"
    kind = detect_archive_type(archive_path)
    if kind not in ("zip", "7z"):
        return False, "Not a valid ZIP/7z archive. Drop the BlueskyFRC_*.zip file itself (do not unzip it first)."
    members = _bfrc_archive_members(archive_path, kind)
    if members is None:
        return False, "Archive is unreadable, incomplete or unsafe. Re-download BlueskyFRC_*.zip from the official page."
    basenames = [Path(m.replace("\\", "/")).name.lower() for m in members]
    if "blueskyfrc64.dll" not in basenames and "blueskyfrc.dll" not in basenames:
        return False, "This archive does not contain BlueskyFRC64.dll — it is not the BFRC ZIP. Download the ZIP (portable) version from the official page."
    if not any(b.startswith("blueskyfrcutil") and b.endswith(".exe") for b in basenames):
        return False, "This archive does not contain BlueskyFRCUtil — it is not the complete BFRC ZIP."

    out_dir = bin_dir / "bfrc"
    staging = bin_dir / ".bfrc_staging"
    backup = bin_dir / ".bfrc_backup"
    try:
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        if kind == "zip":
            with zipfile.ZipFile(archive_path) as zf:
                _safe_extract_zip(zf, staging)
        else:
            tar_exe = shutil.which("tar.exe") or r"C:\Windows\System32\tar.exe"
            rc, out = probe_cmd([str(tar_exe), "-xf", str(archive_path), "-C", str(staging)], timeout=120)
            if rc != 0:
                return False, f"Failed to extract .7z archive ({out.strip()[:120]})"
        dlls = sorted(staging.rglob("BlueskyFRC64.dll"), key=lambda d: len(d.parts)) or \
            sorted(staging.rglob("BlueskyFRC.dll"), key=lambda d: len(d.parts))
        if not dlls:
            return False, "Extracted archive has no BlueskyFRC64.dll."
        # Swap staging into place, keeping the old install until the new
        # one is in position.
        shutil.rmtree(backup, ignore_errors=True)
        if out_dir.exists():
            out_dir.rename(backup)
        try:
            staging.rename(out_dir)
        except OSError:
            if backup.exists() and not out_dir.exists():
                backup.rename(out_dir)
            raise
        shutil.rmtree(backup, ignore_errors=True)
        dll = sorted(out_dir.rglob(dlls[0].name), key=lambda d: len(d.parts))[0]
        reg_ok = register_com_dll(dll)
        reg_note = "DLL registered" if reg_ok else "extracted (run BlueskyFRCUtil.exe once if needed)"
        utils = sorted(out_dir.rglob("BlueskyFRCUtil*.exe"), key=lambda d: len(d.parts))
        if utils and os.name == "nt":
            try:
                subprocess.Popen([str(utils[0])], cwd=str(utils[0].parent),
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                reg_note += "; BlueskyFRCUtil opened — enable AMD Fluid Motion + decode function (external decoder = LAV)"
            except OSError:
                pass
        return True, f"Bluesky FRC installed to {out_dir} [{reg_note}]"
    except Exception as exc:
        return False, f"Bluesky FRC install failed: {exc}"
    finally:
        shutil.rmtree(staging, ignore_errors=True)


class BaseEngineInstallerThread(QThread):
    log_msg = Signal(str)
    progress = Signal(int, str)
    finished_install = Signal(bool, str)

    def __init__(
        self,
        hw: Optional[SystemProfile],
        bin_dir: Path,
        app_dir: Path,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._hw = hw
        self.removed_vendors: set[str] = set()
        self._bin_dir = bin_dir
        self._app_dir = app_dir
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def _http_get_json(self, url: str) -> object:
        req = urllib.request.Request(url, headers={"User-Agent": f"CelScaleStudio/{APP_VERSION}"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _http_get_text(self, url: str, referer: str = "") -> str:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        if referer:
            headers["Referer"] = referer
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read().decode("utf-8", errors="replace")

    def _download(
        self,
        url: str,
        dest: Path,
        label: str,
        base_pct: int,
        span_pct: int,
        referer: str = "",
    ) -> None:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            "Accept": "*/*",
            # Identity so Content-Length describes the bytes we write;
            # a gzip-encoded body would also corrupt archives on disk.
            "Accept-Encoding": "identity",
        }
        if referer:
            headers["Referer"] = referer
        # Download beside dest and only replace it after the transfer
        # completes intact: a truncated/canceled download must neither
        # be mistaken for a finished archive nor destroy a good copy.
        # Large archives (FFmpeg ~119MB) do get cut mid-stream on slow
        # links, so resume with Range from the .part file and retry
        # instead of failing the whole engine install.
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        last_exc: Optional[BaseException] = None
        for attempt in range(5):
            if self._cancel.is_set():
                raise RuntimeError("Canceled by user.")
            have = part.stat().st_size if part.is_file() else 0
            hdrs = dict(headers)
            if have:
                hdrs["Range"] = f"bytes={have}-"
            req = urllib.request.Request(url, headers=hdrs)
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    status = getattr(resp, "status", 200) or 200
                    if have and status != 206:
                        have = 0  # server ignored Range; start over
                    total = 0
                    crange = resp.headers.get("Content-Range") or ""
                    if "/" in crange:
                        try:
                            total = int(crange.rsplit("/", 1)[1])
                        except ValueError:
                            total = 0
                    if not total:
                        try:
                            total = int(resp.headers.get("Content-Length") or 0) + have
                        except (TypeError, ValueError):
                            total = 0
                    read = have
                    with part.open("ab" if have else "wb") as f:
                        while not self._cancel.is_set():
                            chunk = resp.read(256 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                            read += len(chunk)
                            if total > 0:
                                pct = base_pct + int(span_pct * (read / total))
                                self.progress.emit(
                                    min(99, pct),
                                    f"{label} ({read // (1024 * 1024)}/{total // (1024 * 1024)} MB)",
                                )
                if self._cancel.is_set():
                    raise RuntimeError("Canceled by user.")
                if read == 0:
                    raise OSError(f"{label}: download was empty")
                if total > 0 and read != total:
                    raise OSError(
                        f"{label}: truncated download ({read} of {total} bytes)"
                    )
                os.replace(part, dest)
                return
            except RuntimeError:
                raise
            except Exception as exc:  # network cut, truncation, 416, ...
                last_exc = exc
                if attempt < 4 and not self._cancel.is_set():
                    self.progress.emit(
                        base_pct,
                        f"{label}: retry {attempt + 2}/5 ({exc})",
                    )
                    time.sleep(min(2 * (attempt + 1), 8))
        # Keep the .part file: the next install attempt resumes from it.
        raise OSError(f"{label}: download failed after retries: {last_exc}")

    @staticmethod
    def _asset_score(low: str, must: list[str]) -> int:
        """Rank same-release assets: exact/plain builds over variants.

        First-match is ambiguous when a release ships e.g. MPC-HC
        ``.x64.zip`` next to ``.x64.pdb.zip``, or a plain build next
        to debug/source/arm variants that also contain every token.
        """
        score = 0
        if must and low.startswith(must[0]):
            score += 40
        if any(k in low for k in ("x64", "win64", "windows")):
            score += 10
        for bad in ("pdb", "debug", "source", "src", "sdk", "dev",
                    "test", "sample", "arm64", "aarch64", "win32",
                    "32bit", "-xp", "legacy"):
            if bad in low:
                score -= 100
        if "x86" in low and "x64" not in low:
            score -= 100
        return score

    @classmethod
    def _best_asset(cls, assets: list, must: list[str],
                    predicate) -> Optional[tuple[str, str]]:
        cands = []
        for a in assets or []:
            nm = str(a.get("name") or "")
            dl = str(a.get("browser_download_url") or "")
            low = nm.lower()
            if dl and predicate(low):
                # Best score, then shortest (plainest) name.
                cands.append((-cls._asset_score(low, must), len(low), nm, dl))
        if not cands:
            return None
        cands.sort()
        return cands[0][2], cands[0][3]

    def _pick_zip(self, url: str, must: list[str]) -> Optional[tuple[str, str]]:
        try:
            data = self._http_get_json(url)
        except Exception:
            return None
        # Newest release with a candidate wins; within it, best match.
        for rel in (data if isinstance(data, list) else [data]):
            pick = self._best_asset(
                rel.get("assets", []), must,
                lambda low: low.endswith(".zip")
                and all(k in low for k in must),
            )
            if pick:
                return pick
        return None

    def _pick_rigaya_7z(self, repo: str, key: str) -> Optional[tuple[str, str]]:
        data = self._http_get_json(f"https://api.github.com/repos/rigaya/{repo}/releases?per_page=5")
        releases = data if isinstance(data, list) else [data]
        for predicate in (
            lambda low: low.startswith(f"{key}_") and "x64" in low and low.endswith(".7z"),
            lambda low: key in low and "x64" in low and low.endswith(".7z"),
        ):
            for rel in releases:
                pick = self._best_asset(rel.get("assets", []), [key], predicate)
                if pick:
                    return pick
        return None

    def _find_tar(self) -> Optional[Path]:
        for cand in (
            shutil.which("tar.exe"),
            shutil.which("tar"),
            r"C:\Windows\System32\tar.exe" if os.name == "nt" else None,
        ):
            if cand and Path(cand).is_file():
                return Path(cand)
        return None

    def _find_7z(self) -> Optional[Path]:
        for cand in (
            shutil.which("7z.exe"),
            shutil.which("7z"),
            r"C:\Program Files\7-Zip\7z.exe" if os.name == "nt" else None,
            r"C:\Program Files (x86)\7-Zip\7z.exe" if os.name == "nt" else None,
        ):
            if cand and Path(cand).is_file():
                return Path(cand)
        return None

    def _watch_downloads_for_bfrc(self, start_ts: float, timeout_sec: int = 300) -> Optional[Path]:
        dl_dirs: list[Path] = []
        for cand in (
            Path.home() / "Downloads",
            Path(os.environ.get("USERPROFILE", "")) / "Downloads" if os.environ.get("USERPROFILE") else None,
        ):
            if cand and cand.is_dir() and not any(cand.resolve() == d.resolve() for d in dl_dirs):
                dl_dirs.append(cand)
        if not dl_dirs:
            return None
        # A candidate must keep the same size/mtime across two polls and
        # pass archive integrity before it is accepted: the magic bytes
        # alone also match a half-downloaded file, and accepting one
        # ended the watch with a failed install and no retry.
        seen: dict[Path, tuple[int, float, int]] = {}
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline and not self._cancel.is_set():
            if (self._bin_dir / "bfrc").is_dir() and any((self._bin_dir / "bfrc").rglob("BlueskyFRC*.dll")):
                self.log_msg.emit("  [BFRC] Already installed (drag & drop) — ending download watch.")
                return self._bin_dir / "bfrc"
            candidates: list[Path] = []
            for d in dl_dirs:
                try:
                    entries = list(d.iterdir())
                except OSError:
                    continue
                for p in entries:
                    if not p.is_file():
                        continue
                    low = p.name.lower()
                    if not (("bluesky" in low or "bfrc" in low) and low.endswith((".zip", ".7z"))):
                        continue
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    if st.st_mtime < start_ts - 5.0 or st.st_size < 10_000:
                        continue
                    if (p.parent / (p.name + ".crdownload")).exists() or (p.parent / (p.name + ".part")).exists():
                        continue
                    candidates.append(p)
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for p in candidates:
                st = p.stat()
                prev = seen.get(p)
                stable = prev[2] + 1 if prev and prev[:2] == (st.st_size, st.st_mtime) else 0
                seen[p] = (st.st_size, st.st_mtime, stable)
                if stable < 2:
                    continue
                kind = detect_archive_type(p)
                if kind in {"zip", "7z"} and _bfrc_archive_members(p, kind) is not None:
                    return p
                self.log_msg.emit(f"  [BFRC] {p.name} is not a complete BFRC archive yet; still watching...")
                seen[p] = (st.st_size, st.st_mtime, -10)  # recheck later, not every poll
            time.sleep(1.0)
        return None

    def _extract_7z_universal(
        self,
        archive: Path,
        out_dir: Path,
        tmp_dl: Path,
        label: str,
        check_ext: str = "*.exe",
    ) -> tuple[bool, str]:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Stage through an ASCII temp dir: 7zr/tar choke or time out on
        # Korean/space/parenthesis paths (observed 2026-12-25, rc=-1 on a
        # 1.8GB ONNX DLL package under a Korean folder). Extract in temp,
        # then move the tree into place. Large packages get a long timeout.
        import tempfile
        stage = Path(tempfile.mkdtemp(prefix="celscale_extract_"))
        try:
            staged_archive = stage / ("archive" + archive.suffix)
            shutil.copy2(archive, staged_archive)
            # Multi-part archives (.7z.001/.002): copy siblings too.
            for sib in archive.parent.glob(archive.name.rsplit(".",1)[0] + ".*"):
                if sib != archive:
                    shutil.copy2(sib, stage / ("archive" + sib.suffix))
            staged_out = stage / "out"
            staged_out.mkdir()
            timeout = 900 if archive.stat().st_size > 200_000_000 else 300

            def _finish(method: str) -> tuple[bool, str]:
                if not any(staged_out.rglob(check_ext)):
                    return False, f"{method} extracted but {check_ext} not found"
                items = list(staged_out.iterdir())
                if not items:
                    return False, f"{method} extracted but {check_ext} not found"
                # Stage inside out_dir first, then swap via same-volume
                # renames, keeping the previous tree as a backup until
                # every item is in place. Deleting dest before a
                # cross-volume move lost the working install if the
                # move failed or was interrupted.
                incoming = Path(tempfile.mkdtemp(prefix=".celscale_new_", dir=out_dir))
                backup = Path(tempfile.mkdtemp(prefix=".celscale_old_", dir=out_dir))
                placed: list[tuple[Path, Optional[Path]]] = []
                keep_backup = False
                try:
                    for item in items:
                        shutil.move(str(item), str(incoming / item.name))
                    for staged in list(incoming.iterdir()):
                        dest = out_dir / staged.name
                        bak: Optional[Path] = None
                        if dest.exists() or dest.is_symlink():
                            bak = backup / staged.name
                            os.replace(dest, bak)
                        try:
                            os.replace(staged, dest)
                        except Exception:
                            if bak is not None:
                                os.replace(bak, dest)
                            raise
                        placed.append((dest, bak))
                except Exception as exc:
                    for dest, bak in reversed(placed):
                        try:
                            if dest.is_dir() and not dest.is_symlink():
                                shutil.rmtree(dest)
                            else:
                                dest.unlink(missing_ok=True)
                            if bak is not None:
                                os.replace(bak, dest)
                        except OSError:
                            keep_backup = True
                    note = f"; previous files kept in {backup}" if keep_backup else "; previous files restored"
                    return False, f"{method} install into {out_dir} failed ({exc}){note}"
                finally:
                    shutil.rmtree(incoming, ignore_errors=True)
                    if not keep_backup:
                        shutil.rmtree(backup, ignore_errors=True)
                return True, method

            tar_exe = self._find_tar()
            def _extract_progress(exe, label2):
                import subprocess as _sp
                proc = _sp.Popen([str(exe), "x", "-y", "-bsp1", f"-o{staged_out}", str(staged_archive)],
                                 stdout=_sp.PIPE, stderr=_sp.STDOUT, text=True,
                                 creationflags=getattr(_sp, "CREATE_NO_WINDOW", 0))
                last = -1
                buf = ""
                assert proc.stdout is not None
                for chunk in iter(lambda: proc.stdout.read(256), ""):
                    buf += chunk
                    for m in re.finditer(r"(\d+)%", buf):
                        pct = int(m.group(1))
                        if pct >= last + 5 or pct == 100:
                            last = pct
                            self.progress.emit(pct, f"Extracting {label2}: {pct}%")
                    buf = buf[-64:]
                proc.wait(timeout=timeout)
                return proc.returncode

            if tar_exe:
                self.log_msg.emit(f"  Extracting {label} with built-in tar.exe...")
                rc, out = probe_cmd([str(tar_exe), "-xf", str(staged_archive), "-C", str(staged_out)], timeout=timeout)
                if rc == 0:
                    ok, res = _finish("tar.exe")
                    if ok:
                        return True, res
                self.log_msg.emit(f"  tar.exe could not unpack .7z (rc={rc}): {out.strip()[:140]}")

            sz = self._find_7z()
            if sz:
                self.log_msg.emit(f"  Extracting {label} with installed 7z.exe...")
                rc = _extract_progress(sz, label)
                if rc == 0:
                    ok, res = _finish("7z.exe")
                    if ok:
                        return True, res
                self.log_msg.emit(f"  7z.exe failed (rc={rc})")

            seven_zr = stage / "7zr.exe"
            try:
                self.log_msg.emit("  Downloading official standalone 7zr.exe (7-zip.org) to extract .7z...")
                self._download(OFFICIAL_7ZR_URL, seven_zr, "7zr.exe", 95, 1)
                if seven_zr.is_file():
                    rc = _extract_progress(seven_zr, label)
                    if rc == 0:
                        return _finish("auto 7zr.exe")
                    return False, f"7zr.exe failed (rc={rc})"
            except Exception as exc:
                return False, f"7zr.exe download/run failed: {exc}"
            return False, "No working .7z extractor found"
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def _install_rigaya_7z(
        self,
        repo: str,
        key: str,
        folder: str,
        label: str,
        tmp_dl: Path,
        cur: int,
        span: int,
    ) -> tuple[bool, str]:
        rel_url = f"https://github.com/rigaya/{repo}/releases"
        out_dir = self._bin_dir / folder
        try:
            self.log_msg.emit(f"Fetching latest {label} from GitHub...")
            ap = self._pick_rigaya_7z(repo, key)
            if not ap:
                return False, f"{label}: release asset not found\n  Manual download: {rel_url}\n  Extract into: {out_dir}"
            sp = tmp_dl / ap[0]
            self.log_msg.emit(f"Downloading {ap[0]}...")
            self._download(ap[1], sp, label, cur, max(1, span - 2))
            self.progress.emit(min(99, cur + max(1, span - 1)), f"Extracting {label}...")
            fresh = not out_dir.exists()
            ok, method_or_err = self._extract_7z_universal(sp, out_dir, tmp_dl, label, check_ext="*.exe")
            if ok:
                if fresh:
                    inventory = self._inventory(out_dir)
                    if inventory:
                        (out_dir / ".celscale-installed.json").write_text(json.dumps(inventory), encoding="utf-8")
                return True, f"{label} ({ap[0]}) OK [{method_or_err}]"
            return False, f"{label}: auto-extract failed ({method_or_err})\n  Manual: {rel_url} -> {out_dir}"
        except Exception as exc:
            return False, f"{label}: failed ({exc})\n  Manual: {rel_url} -> {out_dir}"

    def _install_mpv(self, tmp_dl: Path, cur: int, span: int) -> tuple[bool, str]:
        out_dir = self._bin_dir / "mpv"
        rel_url = "https://github.com/zhongfly/mpv-winbuild/releases"
        try:
            self.log_msg.emit("Fetching portable mpv player from GitHub...")
            data = self._http_get_json("https://api.github.com/repos/zhongfly/mpv-winbuild/releases?per_page=5")
            releases = data if isinstance(data, list) else [data]
            pick = None
            for predicate in (
                lambda low: low.startswith("mpv-x86_64-")
                and not ("v3" in low or "dev" in low or "debug" in low)
                and low.endswith(".7z"),
                lambda low: "mpv-x86_64" in low and "dev" not in low
                and low.endswith(".7z"),
            ):
                for rel in releases:
                    pick = self._best_asset(rel.get("assets", []), ["mpv"], predicate)
                    if pick:
                        break
                if pick:
                    break
            if not pick:
                return False, f"mpv: release asset not found\n  Manual: {rel_url} -> {out_dir}"
            sp = tmp_dl / pick[0]
            self._download(pick[1], sp, "mpv Player", cur, max(1, span - 1))
            ok, method_or_err = self._extract_7z_universal(sp, out_dir, tmp_dl, "mpv Player", check_ext="mpv.exe")
            if ok:
                return True, f"mpv Player ({pick[0]}) OK [{method_or_err}]"
            return False, f"mpv extract failed ({method_or_err})\n  Manual: {rel_url} -> {out_dir}"
        except Exception as exc:
            return False, f"mpv failed ({exc})\n  Manual: {rel_url} -> {out_dir}"

    def _install_anime4k(self, tmp_dl: Path, cur: int, span: int) -> tuple[bool, str]:
        out_dir = self._bin_dir / "shaders"
        try:
            self.log_msg.emit("Fetching Anime4K GLSL real-time shaders...")
            pick = self._pick_zip("https://api.github.com/repos/bloc97/Anime4K/releases?per_page=5", ["anime4k"])
            if not pick:
                pick = ("Anime4K_v4.0.zip", ANIME4K_FALLBACK_ZIP)
            z = tmp_dl / pick[0]
            self._download(pick[1], z, "Anime4K Shaders", cur, span)
            out_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(z) as zf:
                _safe_extract_zip(zf, out_dir)
            return True, f"Anime4K Shaders ({pick[0]}) OK"
        except Exception as exc:
            return False, f"Anime4K Shaders failed ({exc})\n  Manual: https://github.com/bloc97/Anime4K/releases -> {out_dir}"


    def _install_rife_ov(self, tmp_dl: Path, cur: int, span: int) -> tuple[bool, str]:
        r"""RIFE-OV for NVEncC: model archive + official ONNX DLL package.

        Models: onnx_models_<ver>_rife.zip from rigaya/HWEnc-onnx-models,
        extracted to bin\onnx-models (rife_ov_models.json + rife/*.onnx).
        DLLs: nvenc_vpp_onnx_dlls_<ver>.7z from the same releases, extracted
        beside NVEncC64.exe (onnxruntime + CUDA/cuDNN/TensorRT runtime).
        """
        rel_url = "https://github.com/rigaya/HWEnc-onnx-models/releases"
        api = "https://api.github.com/repos/rigaya/HWEnc-onnx-models/releases?per_page=10"
        model_dir = self._bin_dir / "onnx-models"
        # DLL package is per-encoder (nvenc_/qsvenc_/vceenc_vpp_onnx_dlls);
        # extract each present encoder's package beside its exe.
        # Only this machine's vendors: an AMD box must not download the
        # 1.8GB NVIDIA ONNX DLLs just because a stale nvencc folder exists.
        vendor_enc = {"nvidia": "nvencc", "intel": "qsvenc", "amd": "vceenc"}
        hw_vendors = {g.vendor for g in (self._hw.gpus if self._hw else [])}
        enc_dirs = []
        for vendor, d in vendor_enc.items():
            if vendor in hw_vendors:
                (self._bin_dir / d).mkdir(parents=True, exist_ok=True)
                enc_dirs.append(self._bin_dir / d)
        enc_dirs = enc_dirs or [self._bin_dir / "nvencc"]
        nvencc_dir = enc_dirs[0]
        try:
            data = self._http_get_json(api)
            releases = data if isinstance(data, list) else [data]
            model_pick = None
            dll_picks: dict[str, tuple[str, str]] = {}
            for rel in releases:
                for a in rel.get("assets", []):
                    nm = str(a.get("name") or "")
                    low = nm.lower()
                    dl = str(a.get("browser_download_url") or "")
                    if not dl:
                        continue
                    if model_pick is None and low.startswith("onnx_models_") and low.endswith("_rife.zip"):
                        model_pick = (nm, dl)
                    for prefix in ("nvenc", "qsvenc", "vceenc"):
                        if prefix not in dll_picks and f"{prefix}_vpp_onnx_dlls" in low and low.endswith(".7z"):
                            dll_picks[prefix] = (nm, dl)
            if not model_pick or not dll_picks:
                return False, f"RIFE-OV: release assets not found\n  Manual: {rel_url} -> {model_dir} + DLLs beside encoder exe"
            half = max(1, span // 2)
            z = tmp_dl / model_pick[0]
            self.log_msg.emit(f"Downloading {model_pick[0]}...")
            self._download(model_pick[1], z, "RIFE-OV models", cur, half)
            with zipfile.ZipFile(z) as zf:
                _safe_extract_zip(zf, model_dir)
            if not (model_dir / "rife_ov_models.json").is_file():
                # archive may nest one level; lift manifest dir contents up
                manifests = list(model_dir.rglob("rife_ov_models.json"))
                if manifests:
                    src = manifests[0].parent
                    for child in src.iterdir():
                        shutil.move(str(child), str(model_dir / child.name))
            done_dlls = []
            # Folder names differ from DLL-package prefixes for NVIDIA:
            # bin\nvencc vs nvenc_vpp_onnx_dlls_*.7z. Never fall back to
            # another vendor's package — it cannot load in this encoder.
            dir_to_prefix = {"nvencc": "nvenc", "qsvenc": "qsvenc", "vceenc": "vceenc"}
            for enc_dir in enc_dirs:
                pick = dll_picks.get(dir_to_prefix.get(enc_dir.name, enc_dir.name))
                if not pick:
                    return False, (
                        f"RIFE-OV: no ONNX DLL package for {enc_dir.name} in the "
                        f"latest releases\n  Manual: {rel_url} -> {enc_dir}"
                    )
                sp = tmp_dl / pick[0]
                if not sp.is_file():
                    self.log_msg.emit(f"Downloading {pick[0]}...")
                    self._download(pick[1], sp, "ONNX Runtime DLLs", cur + half, max(1, span - half - 1))
                ok, method_or_err = self._extract_7z_universal(sp, enc_dir, tmp_dl, "ONNX Runtime DLLs", check_ext="onnxruntime.dll")
                if not ok:
                    return False, f"RIFE-OV DLL extract failed ({method_or_err})\n  Manual: {rel_url} -> {enc_dir}"
                # DLLs must sit beside the encoder exe, not in a nested folder.
                for dll in list(enc_dir.rglob("*.dll")):
                    if dll.parent != enc_dir and not (enc_dir / dll.name).exists():
                        shutil.move(str(dll), str(enc_dir / dll.name))
                done_dlls.append(pick[0])
            return True, f"RIFE-OV models ({model_pick[0]}) + ONNX DLLs ({', '.join(sorted(set(done_dlls)))}) OK"
        except Exception as exc:
            return False, f"RIFE-OV failed ({exc})\n  Manual: {rel_url} -> {model_dir} + DLLs beside NVEncC64.exe"

    def _asset_or_download(self, name, url, dest, label, cur, span):
        for cand in (Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "assets" / name,
                     Path(__file__).parent / "assets" / name,
                     Path(sys.executable).parent / "assets" / name,
                     Path(sys.executable).parent / "app" / "assets" / name):
            if cand.is_file():
                shutil.copy2(cand, dest)
                self.log_msg.emit(f"[asset] bundled {name}")
                return
        self._download(url, dest, label, cur, span)

    def _install_vsmlrt(self, tmp_dl: Path, cur: int, span: int) -> tuple[bool, str]:
        """VapourSynth R73 portable + vs-mlrt v15.14 CUDA + ffms2 + plugins.

        Component-wise: each piece (portable VS, vs-mlrt package, ffms2,
        akarin, MiscFilters, pip deps, vsmlrt.py) is checked first and
        only the missing piece is installed. The old version re-downloaded
        everything on every run and returned True unconditionally, so a
        persistently failing piece (e.g. pip) looped forever while the
        log said OK. Success is now decided by re-discovery + the backend
        probe, with the probe's import error reported verbatim.
        """
        vs_dir = self._bin_dir / "vapoursynth"
        plugins = vs_dir / "vs-plugins"
        failures: list[str] = []
        optional_failures: list[str] = []

        def has(pattern: str, root: Path = vs_dir) -> bool:
            return root.is_dir() and any(root.rglob(pattern))

        try:
            # A. VapourSynth portable
            if (vs_dir / "vspipe.exe").is_file() and (vs_dir / "python.exe").is_file():
                self.log_msg.emit("[vsmlrt] VapourSynth portable present; skipping")
            else:
                ps1 = tmp_dl / "Install-Portable-VapourSynth-R73.ps1"
                self._download("https://github.com/vapoursynth/vapoursynth/releases/download/R73/Install-Portable-VapourSynth-R73.ps1", ps1, "VapourSynth", cur, span)
                rc, out = probe_cmd(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1), "-TargetFolder", str(vs_dir), "-Unattended"], timeout=900)
                self.log_msg.emit(f"[vsmlrt] portable install rc={rc}")
                if rc != 0 or not (vs_dir / "vspipe.exe").is_file():
                    failures.append(f"VapourSynth portable (rc={rc})")
            py = vs_dir / "python.exe"
            plugins.mkdir(parents=True, exist_ok=True)

            # C. vs-mlrt CUDA package (plugin DLLs + models + TRT runtime)
            if has("vsmlrt.py", plugins) and has("*rife*.onnx", plugins / "models"):
                self.log_msg.emit("[vsmlrt] vs-mlrt package present; skipping download")
            else:
                for part in ("001", "002"):
                    name = f"vsmlrt-windows-x64-cuda.v15.14.7z.{part}"
                    self._download(f"https://github.com/AmusementClub/vs-mlrt/releases/download/v15.14/{name}", tmp_dl / name, "vs-mlrt", cur, span)
                ok, err = self._extract_7z_universal(tmp_dl / "vsmlrt-windows-x64-cuda.v15.14.7z.001", plugins, tmp_dl, "vs-mlrt", check_ext="*.dll")
                self.log_msg.emit(f"[vsmlrt] extract ok={ok}")
                if not ok:
                    failures.append(f"vs-mlrt package extract ({err})")

            # E. ffms2 source plugin (required)
            if has("*ffms2*.dll"):
                self.log_msg.emit("[vsmlrt] ffms2 present; skipping")
            else:
                if py.is_file() and (vs_dir / "vsrepo.py").is_file():
                    rc, out = probe_cmd([str(py), str(vs_dir / "vsrepo.py"), "-p", "update"], timeout=300)
                    self.log_msg.emit(f"[vsmlrt] vsrepo update rc={rc} {out.strip()[:200]}")
                    rc, out = probe_cmd([str(py), str(vs_dir / "vsrepo.py"), "-p", "install", "ffms2"], timeout=600)
                    self.log_msg.emit(f"[vsmlrt] ffms2 vsrepo rc={rc} {out.strip()[:300]}")
                if not has("*ffms2*.dll"):
                    try:
                        ff = tmp_dl / "ffms2-5.0-msvc.7z"
                        self._asset_or_download("ffms2-5.0-msvc.7z", "https://github.com/FFMS/ffms2/releases/download/5.0/ffms2-5.0-msvc.7z", ff, "ffms2", 96, 1)
                        self._extract_7z_universal(ff, plugins / "ffms2", tmp_dl, "ffms2", check_ext="*.dll")
                    except Exception as exc:
                        self.log_msg.emit(f"[vsmlrt] ffms2 direct failed: {exc}")
                if not has("*ffms2*.dll"):
                    failures.append("ffms2 source plugin")

            # F. Optional plugins: failure never blocks or re-triggers install
            for label, pattern, asset, url, folder in (
                ("akarin", "*akarin*.dll", "akarin.7z",
                 "https://github.com/AkarinVS/vapoursynth-plugin/releases/download/v0.96/akarin-release-lexpr-amd64-v0.96g3.7z", "akarin"),
                ("MiscFilters", "*miscfilters*.dll", "miscfilters-r2.7z",
                 "https://github.com/vapoursynth/vs-miscfilters-obsolete/releases/download/R2/miscfilters-r2.7z", "miscfilters"),
            ):
                if has(pattern):
                    self.log_msg.emit(f"[vsmlrt] {label} present; skipping")
                    continue
                try:
                    arc = tmp_dl / asset
                    self._asset_or_download(asset, url, arc, label, 97, 1)
                    ok, err = self._extract_7z_universal(arc, plugins / folder, tmp_dl, label, check_ext="*.dll")
                    if not ok or not has(pattern):
                        optional_failures.append(label)
                except Exception as exc:
                    self.log_msg.emit(f"[vsmlrt] {label} failed: {exc}")
                    optional_failures.append(label)

            # B. pip dependencies + vsmlrt.py at the VS root
            if py.is_file():
                rc, _ = probe_cmd([str(py), "-c", "import packaging, numpy, onnx"], timeout=60)
                if rc == 0:
                    self.log_msg.emit("[vsmlrt] pip deps present; skipping")
                else:
                    rc, out = probe_cmd([str(py), "-m", "pip", "install", "packaging", "numpy", "onnx"], timeout=600)
                    self.log_msg.emit(f"[vsmlrt] pip deps rc={rc}")
                    if rc != 0:
                        failures.append(f"pip deps packaging/numpy/onnx (rc={rc})")
            if (vs_dir / "vsmlrt.py").is_file():
                self.log_msg.emit("[vsmlrt] vsmlrt.py present; skipping copy")
            else:
                copied = False
                for cand in sorted(plugins.rglob("vsmlrt.py"), key=lambda d: len(d.parts)):
                    shutil.copy2(cand, vs_dir / "vsmlrt.py")
                    self.log_msg.emit(f"[vsmlrt] vsmlrt.py from {cand}")
                    copied = True
                    break
                if not copied:
                    failures.append("vsmlrt.py (not in extracted package)")

            # Verdict by re-discovery + probe, never by assumption. Note
            # the probe proves import + core.trt namespace, not a full
            # TensorRT engine build; that happens on first encode.
            ep = discover_engine_inventory(self._bin_dir, self._app_dir)
            missing_bits = []
            if not ep.vspipe:
                missing_bits.append("vspipe")
            if "trt" not in ep.vsmlrt_backends:
                missing_bits.append("TensorRT backend (core.trt)"
                                    + (f": {ep.vs_probe_error}" if ep.vs_probe_error else ""))
            if not (ep.vspipe and any(ep.vspipe.parent.rglob("*ffms2*.dll"))):
                missing_bits.append("ffms2")
            if not (ep.vspipe and (ep.vspipe.parent / "vsmlrt.py").is_file()):
                missing_bits.append("vsmlrt.py")
            if not (ep.vspipe and any((ep.vspipe.parent / "vs-plugins" / "models").rglob("*rife*.onnx"))):
                missing_bits.append("RIFE model")
            if failures or missing_bits:
                detail = "; ".join(dict.fromkeys(failures + missing_bits))
                return False, f"vs-mlrt incomplete: {detail}"
            note = "vs-mlrt OK [import + core.trt verified; engine build on first encode]"
            if optional_failures:
                note += f" (optional missing: {', '.join(optional_failures)})"
            return True, note
        except Exception as exc:
            return False, f"vs-mlrt failed ({exc})"

    def _install_bfrc(self, tmp_dl: Path, cur: int, span: int) -> tuple[bool, str]:
        """BFRC is never bundled or auto-downloaded (license).

        Open the official page, tell the user exactly what to click, and
        watch Downloads / accept drag & drop. The studio shows the full
        guide popup before installation starts; the marker below makes it
        show the guide again if the watch times out.
        """
        try:
            self.log_msg.emit(
                f"  [BFRC] Opening official page in browser: {BFRC_PAGE_URL}\n"
                "  [BFRC] 1) Scroll to the Download section at the very bottom of the page.\n"
                "  [BFRC] 2) Click the ZIP (portable) version — not the installer (.exe).\n"
                "  [BFRC] 3) Keep the download tab open; after a few seconds' countdown the ZIP downloads automatically.\n"
                "  [BFRC] 4) Do not unzip BlueskyFRC_*.zip. Drag & drop it onto the CelScale window,\n"
                "  [BFRC]    or leave it in Downloads — watching that folder for up to 5 minutes..."
            )
            self.progress.emit(min(99, cur + max(1, span // 2)), "Bluesky FRC: Waiting for browser download (up to 5 min)...")
            start_ts = time.time()
            webbrowser.open(BFRC_PAGE_URL)
            dl_file = self._watch_downloads_for_bfrc(start_ts, timeout_sec=300)
            if dl_file and dl_file.is_dir():
                return True, "Bluesky FRC installed via drag & drop."
            if dl_file:
                self.log_msg.emit(f"  [BFRC] Detected {dl_file.name} in Downloads — installing automatically...")
                return install_bfrc_from_archive(dl_file, self._bin_dir)
            return (
                False,
                "BFRC_MANUAL_GUIDE\n"
                "Bluesky FRC: no completed ZIP download was detected in 5 minutes.\n"
                "  1) On the official page, scroll to Download at the bottom and click the ZIP (portable) version.\n"
                "  2) Keep the countdown tab open until BlueskyFRC_*.zip finishes downloading (pause ad-blocker for bluesky-soft.com if it never starts).\n"
                "  3) Drag & drop the ZIP file itself onto the CelScale window — it installs into app\\bin\\bfrc automatically.",
            )
        except Exception as exc:
            return False, f"Bluesky FRC failed ({exc})\n  Manual: {BFRC_PAGE_URL}"

    def _install_lav(self, tmp_dl: Path, cur: int, span: int) -> tuple[bool, str]:
        """LAV Filters x64, registered: splitter/decoder DirectShowSource
        needs before BFRC can join the graph (MKV etc. have no stock graph)."""
        out_dir = self._bin_dir / "lav"
        rel_url = "https://github.com/Nevcairiel/LAVFilters/releases"
        try:
            self.log_msg.emit("Fetching LAV Filters x64 (DirectShow splitter/decoder for BFRC)...")
            pick = self._pick_zip(
                "https://api.github.com/repos/Nevcairiel/LAVFilters/releases?per_page=5",
                ["lavfilters", "x64"],
            )
            if not pick:
                return False, f"LAV Filters: release asset not found\n  Manual: {rel_url} -> {out_dir}"
            z = tmp_dl / pick[0]
            self._download(pick[1], z, "LAV Filters", cur, span)
            with zipfile.ZipFile(z) as zf:
                _safe_extract_zip(zf, out_dir)
            failed = []
            for name in ("LAVSplitter.ax", "LAVVideo.ax", "LAVAudio.ax"):
                ax = next(out_dir.rglob(name), None)
                if ax is None or not register_com_dll(ax):
                    failed.append(name)
            if failed:
                return False, (
                    f"LAV Filters extracted but registration failed for {', '.join(failed)} "
                    "(approve the admin prompt, or run install_*.bat as administrator)."
                )
            return True, f"LAV Filters ({pick[0]}) OK [registered]"
        except Exception as exc:
            return False, f"LAV Filters failed ({exc})\n  Manual: {rel_url} -> {out_dir}"

    def _install_mpc_hc(self, tmp_dl: Path, cur: int, span: int) -> tuple[bool, str]:
        """MPC-HC portable x64: DirectShow player CelScale preconfigures with
        BFRC as a Preferred external filter for real-time Fluid Motion."""
        out_dir = self._bin_dir / "mpc-hc"
        rel_url = "https://github.com/clsid2/mpc-hc/releases"
        try:
            self.log_msg.emit("Fetching MPC-HC portable x64 (BFRC real-time player)...")
            pick = self._pick_zip(
                "https://api.github.com/repos/clsid2/mpc-hc/releases?per_page=5",
                ["mpc-hc.", ".x64"],
            )
            if not pick:
                return False, f"MPC-HC: release asset not found\n  Manual: {rel_url} -> {out_dir}"
            z = tmp_dl / pick[0]
            self._download(pick[1], z, "MPC-HC", cur, span)
            with zipfile.ZipFile(z) as zf:
                _safe_extract_zip(zf, out_dir)
            exe = next(out_dir.rglob("mpc-hc64.exe"), None)
            if exe is None:
                return False, f"MPC-HC extracted but mpc-hc64.exe not found.\n  Manual: {rel_url} -> {out_dir}"
            ini = exe.with_suffix(".ini")  # portable mode: settings next to exe
            if not ini.is_file():
                ini.write_text("", encoding="utf-8")
            return True, f"MPC-HC ({pick[0]}) OK [portable]"
        except Exception as exc:
            return False, f"MPC-HC failed ({exc})\n  Manual: {rel_url} -> {out_dir}"

    def _install_avisynth_portable(self, tmp_dl: Path, cur: int, span: int) -> tuple[bool, str]:
        out_dir = self._bin_dir / "avisynth"
        rel_url = "https://github.com/AviSynth/AviSynthPlus/releases"
        try:
            self.log_msg.emit("Fetching portable AviSynth+ (DirectShow bridge for BFRC)...")
            data = self._http_get_json("https://api.github.com/repos/AviSynth/AviSynthPlus/releases?per_page=5")
            releases = data if isinstance(data, list) else [data]
            asset_pick = None
            for rel in releases:
                asset_pick = self._best_asset(
                    rel.get("assets", []), ["avisynth"],
                    lambda low: "filesonly" in low and low.endswith(".7z"),
                )
                if asset_pick:
                    break
            if not asset_pick:
                return False, f"AviSynth+ portable asset not found.\n  Manual: {rel_url} -> {out_dir}"
            sp = tmp_dl / asset_pick[0]
            self._download(asset_pick[1], sp, "AviSynth+", cur, max(1, span - 1))
            ok, method_or_err = self._extract_7z_universal(sp, out_dir, tmp_dl, "AviSynth+", check_ext="*.dll")
            if ok:
                def _is_x64(p: Path) -> bool:
                    # Judge by path inside the archive only; an "x64"
                    # ancestor above out_dir must not tag x86 files.
                    try:
                        parts = p.relative_to(out_dir).parts[:-1]
                    except ValueError:
                        parts = p.parent.parts
                    return any("x64" in part.lower() for part in parts)

                x64_dlls = sorted(
                    (p for p in out_dir.rglob("AviSynth.dll") if _is_x64(p)),
                    key=lambda p: (len(p.parts), str(p)),
                )
                if x64_dlls and x64_dlls[0].resolve() != (out_dir / "AviSynth.dll").resolve():
                    shutil.copy2(x64_dlls[0], out_dir / "AviSynth.dll")
                dss = [p for p in out_dir.rglob("DirectShowSource.dll") if _is_x64(p)]
                if not dss:
                    return False, "AviSynth+ extracted but x64 DirectShowSource.dll plugin is missing — BFRC bridge cannot work."
                # FFmpeg's zip nests the exe (ffmpeg-*/bin/ffmpeg.exe), so
                # bin\ffmpeg\ffmpeg.exe does not exist; find the real
                # exe(s) and put AviSynth.dll beside each.
                ff_root = self._bin_dir / "ffmpeg"
                ff_exes = sorted(
                    ff_root.rglob("ffmpeg.exe") if ff_root.is_dir() else [],
                    key=lambda p: (p.parent.name.lower() != "bin", len(p.parts), str(p)),
                )
                copied = 0
                if x64_dlls:
                    for ff in ff_exes:
                        try:
                            shutil.copy2(x64_dlls[0], ff.parent / "AviSynth.dll")
                            copied += 1
                        except OSError:
                            pass
                note = (
                    "AviSynth.dll copied beside ffmpeg.exe"
                    if copied else
                    "ffmpeg.exe not found yet — AviSynth.dll not copied beside it"
                )
                return True, f"AviSynth+ ({asset_pick[0]}) OK [{method_or_err}, DirectShowSource plugin present; {note}]"
            return False, f"AviSynth+ extract failed ({method_or_err})\n  Manual: {rel_url} -> {out_dir}"
        except Exception as exc:
            return False, f"AviSynth+ failed ({exc})\n  Manual: {rel_url} -> {out_dir}"


    @staticmethod
    def _inventory(root: Path) -> dict:
        files = {}
        for path in root.rglob("*"):
            if path.is_symlink() or path.is_junction():
                return {}
            if path.is_file() and path != root / ".celscale-installed.json":
                st = path.stat()
                files[str(path.relative_to(root))] = [st.st_size, st.st_mtime_ns]
        return files

    def _diet_engines(self) -> None:
        """Only retire unchanged, privately installed vendor packages after a second probe."""
        if not self._hw or not self.removed_vendors or self._cancel.is_set():
            return
        vendors = {g.vendor for g in self._hw.gpus}
        if not vendors or "unknown" in vendors:
            return
        confirmed, _ = detect_gpu_devices()
        if {g.vendor for g in confirmed} != vendors:
            self.log_msg.emit("[Sync] GPU probes disagree. Keeping installed engines.")
            return
        for vendor, folder in (("nvidia", "nvencc"), ("intel", "qsvenc"), ("amd", "vceenc")):
            if vendor not in self.removed_vendors or vendor in vendors:
                continue
            target = self._bin_dir / folder
            marker = target / ".celscale-installed.json"
            try:
                if (not marker.is_file() or target.is_symlink() or target.is_junction()
                        or target.resolve().parent != self._bin_dir.resolve()):
                    continue
                inventory = self._inventory(target)
                if not inventory or json.loads(marker.read_text(encoding="utf-8")) != inventory:
                    self.log_msg.emit(f"[Sync] Kept modified {folder}")
                    continue
                shutil.rmtree(target)
                self.log_msg.emit(f"[Sync] Removed inactive {folder}")
            except (ValueError, OSError) as exc:
                self.log_msg.emit(f"[Sync] {folder}: {exc}")

    def run(self) -> None:
        if os.name != "nt":
            self.finished_install.emit(False, "Auto-installer targets Windows x64 builds.")
            return
        self._bin_dir.mkdir(parents=True, exist_ok=True)
        tmp_dl = self._bin_dir / "_downloads"
        tmp_dl.mkdir(parents=True, exist_ok=True)
        # Lock so a second CelScale instance's startup cleanup does not
        # delete downloads mid-install (observed 2026-12-25: dropping the
        # BFRC zip on the exe started instance #2, whose cleanup removed
        # _downloads and broke AviSynth/LAV/MPC-HC installs).
        try:
            (tmp_dl / ".installing").write_text(str(os.getpid()), encoding="utf-8")
        except OSError:
            pass
        notes: list[str] = []
        all_ok = True

        fresh_ep = discover_engine_inventory(self._bin_dir, self._app_dir)
        tasks = get_missing_recommended_engines(self._hw, self._bin_dir, self._app_dir, ep_override=fresh_ep)

        if not tasks:
            self._diet_engines()
            shutil.rmtree(tmp_dl, ignore_errors=True)
            self.progress.emit(100, "All engines present.")
            self.finished_install.emit(True, "All recommended engines & player components are already installed.")
            return

        span, cur = max(1, 95 // len(tasks)), 0
        try:
            self._install_items = list(tasks)
            for item in tasks:
                if self._cancel.is_set():
                    all_ok = False
                    break
                if item == "ffmpeg":
                    try:
                        self.log_msg.emit("Downloading FFmpeg essentials...")
                        z = tmp_dl / "ffmpeg.zip"
                        # gyan.dev is a single slow server (observed
                        # truncation at 96/119MB). The same essentials
                        # zip is mirrored on GitHub (GyanD/codexffmpeg),
                        # whose CDN is far faster; use it first and fall
                        # back to gyan.dev. A .part from one source must
                        # not resume against the other (versions differ).
                        urls = []
                        try:
                            data = self._http_get_json(
                                "https://api.github.com/repos/GyanD/codexffmpeg/releases/latest")
                            for a in data.get("assets", []):
                                if str(a.get("name", "")).endswith("essentials_build.zip"):
                                    urls.append(str(a["browser_download_url"]))
                                    break
                        except Exception:
                            pass
                        urls.append("https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip")
                        last_exc = None
                        for url in urls:
                            try:
                                self._download(url, z, "FFmpeg", cur, span)
                                last_exc = None
                                break
                            except Exception as exc:
                                last_exc = exc
                                (tmp_dl / "ffmpeg.zip.part").unlink(missing_ok=True)
                        if last_exc is not None:
                            raise last_exc
                        with zipfile.ZipFile(z) as zf:
                            _safe_extract_zip(zf, self._bin_dir / "ffmpeg")
                        notes.append("FFmpeg OK")
                    except Exception as exc:
                        all_ok = False
                        notes.append(f"FFmpeg failed ({exc})\n  Manual: https://github.com/GyanD/codexffmpeg/releases (essentials_build.zip) or https://www.gyan.dev/ffmpeg/builds/ -> {self._bin_dir / 'ffmpeg'}")
                elif item == "rife":
                    try:
                        pick = self._pick_zip("https://api.github.com/repos/nihui/rife-ncnn-vulkan/releases?per_page=10", ["windows"])
                        if pick:
                            z = tmp_dl / pick[0]
                            self._download(pick[1], z, "RIFE", cur, span)
                            with zipfile.ZipFile(z) as zf:
                                _safe_extract_zip(zf, self._bin_dir / "rife")
                            notes.append(f"RIFE ({pick[0]}) OK")
                        else:
                            all_ok = False
                            notes.append(f"RIFE: release lookup failed\n  Manual: https://github.com/nihui/rife-ncnn-vulkan/releases -> {self._bin_dir / 'rife'}")
                    except Exception as exc:
                        all_ok = False
                        notes.append(f"RIFE failed ({exc})\n  Manual: https://github.com/nihui/rife-ncnn-vulkan/releases -> {self._bin_dir / 'rife'}")
                elif item == "realesrgan":
                    try:
                        self.log_msg.emit("Fetching Real-ESRGAN portable Windows build...")
                        pick = self._pick_zip(
                            "https://api.github.com/repos/xinntao/Real-ESRGAN/releases?per_page=25",
                            ["realesrgan", "ncnn", "windows"],
                        )
                        if not pick:
                            pick = ("realesrgan-ncnn-vulkan-20220424-windows.zip", OFFICIAL_REALESRGAN_WIN_ZIP)
                        z = tmp_dl / pick[0]
                        self._download(pick[1], z, "Real-ESRGAN", cur, span)
                        with zipfile.ZipFile(z) as zf:
                            _safe_extract_zip(zf, self._bin_dir / "realesrgan")
                        notes.append(f"Real-ESRGAN ({pick[0]}) OK")
                    except Exception as exc:
                        all_ok = False
                        notes.append(f"Real-ESRGAN failed ({exc})\n  Manual: https://github.com/xinntao/Real-ESRGAN/releases -> {self._bin_dir / 'realesrgan'}")
                elif item == "realcugan":
                    try:
                        pick = self._pick_zip("https://api.github.com/repos/nihui/realcugan-ncnn-vulkan/releases?per_page=10", ["windows"])
                        if pick:
                            z = tmp_dl / pick[0]
                            self._download(pick[1], z, "Real-CUGAN", cur, span)
                            with zipfile.ZipFile(z) as zf:
                                _safe_extract_zip(zf, self._bin_dir / "realcugan")
                            notes.append(f"Real-CUGAN ({pick[0]}) OK")
                        else:
                            all_ok = False
                            notes.append(f"Real-CUGAN: release lookup failed\n  Manual: https://github.com/nihui/realcugan-ncnn-vulkan/releases -> {self._bin_dir / 'realcugan'}")
                    except Exception as exc:
                        all_ok = False
                        notes.append(f"Real-CUGAN failed ({exc})\n  Manual: https://github.com/nihui/realcugan-ncnn-vulkan/releases -> {self._bin_dir / 'realcugan'}")
                elif item == "mpv":
                    ok_m, msg_m = self._install_mpv(tmp_dl, cur, span)
                    all_ok = all_ok and ok_m
                    notes.append(msg_m)
                elif item == "anime4k":
                    ok_s, msg_s = self._install_anime4k(tmp_dl, cur, span)
                    all_ok = all_ok and ok_s
                    notes.append(msg_s)
                elif item == "nvencc":
                    ok_r, msg_r = self._install_rigaya_7z("NVEnc", "nvencc", "nvencc", "NVEncC64", tmp_dl, cur, span)
                    all_ok = all_ok and ok_r
                    notes.append(msg_r)
                elif item == "qsvenc":
                    ok_r, msg_r = self._install_rigaya_7z("QSVEnc", "qsvencc", "qsvenc", "QSVEncC64", tmp_dl, cur, span)
                    all_ok = all_ok and ok_r
                    notes.append(msg_r)
                elif item == "vceenc":
                    ok_r, msg_r = self._install_rigaya_7z("VCEEnc", "vceencc", "vceenc", "VCEEncC64", tmp_dl, cur, span)
                    all_ok = all_ok and ok_r
                    notes.append(msg_r)
                elif item == "vsmlrt":
                    ok_o, msg_o = self._install_vsmlrt(tmp_dl, cur, span)
                    all_ok = all_ok and ok_o
                    notes.append(msg_o)
                elif item == "bfrc":
                    ok_b, msg_b = self._install_bfrc(tmp_dl, cur, span)
                    all_ok = all_ok and ok_b
                    notes.append(msg_b)
                elif item == "lav":
                    ok_l, msg_l = self._install_lav(tmp_dl, cur, span)
                    all_ok = all_ok and ok_l
                    notes.append(msg_l)
                elif item == "mpc_hc":
                    ok_p, msg_p = self._install_mpc_hc(tmp_dl, cur, span)
                    all_ok = all_ok and ok_p
                    notes.append(msg_p)
                elif item == "avisynth":
                    ok_a, msg_a = self._install_avisynth_portable(tmp_dl, cur, span)
                    all_ok = all_ok and ok_a
                    notes.append(msg_a)
                cur += span
            if all_ok:
                self._diet_engines()
            self.progress.emit(100, "Done")
            self.finished_install.emit(all_ok, "\n".join(notes))
        except Exception as exc:
            self.finished_install.emit(False, f"{exc}\n\nManual folder: {self._bin_dir}")
        finally:
            shutil.rmtree(tmp_dl, ignore_errors=True)