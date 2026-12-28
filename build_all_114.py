"""Build CelScale 1.5.1 (APP_BUILD) + CelScale-BFRC-20 diagnostic.

Run from the CelScale_temp folder:  python build_all_114.py
(or double-click it if .py is associated with Python)
Output is tee'd to build114.log next to this file.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "build114.log"


def run(cmd, log):
    log.write(f"\n$ {' '.join(map(str, cmd))}\n")
    log.flush()
    print("$", " ".join(map(str, cmd)), flush=True)
    proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        print(line, end="")
        log.write(line)
    proc.wait()
    log.write(f"[exit {proc.returncode}]\n")
    log.flush()
    return proc.returncode


def main():
    with LOG.open("w", encoding="utf-8") as log:
        # Main app (onefile). build_exe.bat ends with pause; stdin is
        # DEVNULL above so it returns immediately.
        rc1 = run(["cmd", "/c", "build_exe.bat"], log)
        rc2 = 0  # BFRC diagnostic retired: BFRC verified on RX 570 (build 119+)
        import re
        build = re.search(r"APP_BUILD = (\d+)",
                          (ROOT / "celscale_i18n.py").read_text(encoding="utf-8")).group(1)
        for name in (f"dist/CelScale-1.5.1-{build}.exe",):
            p = ROOT / name
            msg = f"{name}: {p.stat().st_size:,} bytes" if p.is_file() else f"{name}: MISSING"
            print(msg)
            log.write(msg + "\n")
        print(f"main rc={rc1} diagnostic rc={rc2} log={LOG}")
        return 0 if rc1 == 0 and rc2 == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
