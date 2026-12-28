"""Compare real trial outputs with source strokes and withheld source frames."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import subprocess
import unicodedata

import numpy as np
from celscale_hw_advisor import CREATE_NO_WINDOW


@dataclass(frozen=True)
class Fidelity:
    lines: float
    strokes: float | None
    motion: float | None
    artifacts: float
    repeats: float | None
    ocr: float | None = None

    def penalty(self):
        # Relative ranking costs, not percentages of human-perceived quality.
        return (5*(1-self.lines) + (3*(1-self.strokes) if self.strokes is not None else 0)
                + (2*(1-self.motion) if self.motion is not None else 0)
                + 8*self.artifacts + 2*(self.repeats or 0)
                + (2*(1-self.ocr) if self.ocr is not None else 0))

    def summary(self):
        return " ".join(f"{k}={v:.3f}" if v is not None else f"{k}=n/a" for k,v in vars(self).items())


def _tiles(a):
    h,w = a.shape
    h,w = h//16, w//16
    return a[:16*h,:16*w].reshape(h,16,w,16).sum(axis=(1,3))


def _edges(x):
    # Signed gradients keep the two sides of thin strokes distinct.
    return x[1:-1,2:]-x[1:-1,:-2], x[2:,1:-1]-x[:-2,1:-1]


def _blur3(a):
    p = np.pad(a, 1, mode="edge")
    return (p[:-2,:-2]+p[:-2,1:-1]+p[:-2,2:]+p[1:-1,:-2]+p[1:-1,1:-1]
            +p[1:-1,2:]+p[2:,:-2]+p[2:,1:-1]+p[2:,2:])//9


def contours(ref, out):
    rx,ry = _edges(ref)
    ox,oy = _edges(out)
    r = np.abs(rx)+np.abs(ry)
    o = np.abs(ox)+np.abs(oy)
    # Soft mask + blurred magnitudes: a hard >=32 threshold made a faint
    # line's deletion score a perfect 1.0 while a 2px shift scored the
    # same 0.0 as full deletion. Blur gives ~1px alignment tolerance;
    # the soft ramp keeps faint strokes visible to the score.
    mask = np.clip((np.maximum(r,o)-12)/40, 0, 1)
    miss = _tiles((np.abs(_blur3(rx)-_blur3(ox))+np.abs(_blur3(ry)-_blur3(oy)))*mask)
    total = _tiles((r+o)*mask)
    if total.size == 0:
        return 1.0, None
    # miss is bounded by total/2 (deleted output), so scale by 2 to
    # keep the full 0..1 range: deleted=0, identical=1.
    line = max(0.0, 1-2*float(miss.sum())/max(1,int(total.sum())))
    # Dense horizontal AND vertical strokes are potential subtitles, signs or line art.
    glyphs = (_tiles(np.abs(rx)>30)>=12) & (_tiles(np.abs(ry)>30)>=12)
    stroke = None
    if glyphs.any():
        stroke = max(0.0, 1-2*float(np.mean(miss[glyphs]/np.maximum(1,total[glyphs]))))
    return line,stroke


def _damage(ref, out, stable=None):
    # A single sharpening halo should not outweigh broad checkerboard damage.
    c = ref[1:-1,1:-1]
    quiet = np.ones_like(c,dtype=bool)
    for n in (ref[:-2,1:-1],ref[2:,1:-1],ref[1:-1,:-2],ref[1:-1,2:]):
        quiet &= np.abs(c-n)<8
    if stable is not None:
        quiet &= stable[1:-1,1:-1]
    # A uniform color change is not a grid. Require unexpected local structure.
    mid = out[1:-1,1:-1]
    lap = 4*mid-out[:-2,1:-1]-out[2:,1:-1]-out[1:-1,:-2]-out[1:-1,2:]
    extra = (np.abs(mid-c)>22) & quiet & (np.abs(lap)>32)
    counts = _tiles(extra)
    if stable is not None:
        # Nearby moving contours are scored by the withheld-frame error.
        counts[_tiles(stable[1:-1,1:-1]) < 236] = 0
    blocks = counts.ravel()
    if blocks.size == 0:
        return 0.0
    k = max(1,blocks.size//200)
    return min(1.,float(np.partition(blocks,-k)[-k:].mean())/80)


def compare(ref, out, ratio, withheld):
    """Even reference frames fed the pipeline. Odd ones are unseen ground truth."""
    lines, strokes, motion, damage, repeats = [],[],[],[],[]
    step = 2 if withheld else 1
    if len(ref)<(13 if withheld else 7) or len(out)<round(4*ratio)+1:
        raise ValueError("insufficient trial frames")
    for i in (0,2,4,6):
        k = round(i*ratio)
        if k>=len(out) or abs(k-i*ratio)>.08:
            continue
        a,b = ref[i*step].astype(np.int16),out[k].astype(np.int16)
        line,stroke = contours(a,b)
        lines.append(line)
        if stroke is not None:
            strokes.append(stroke)
        damage.append(_damage(a,b))
    if withheld:
        for i in (0,1,2,3,4,5,6,7):
            k = round((i+.5)*ratio)
            if k>=len(out) or 2*i+2>=len(ref) or not i < k/ratio < i+1:
                continue
            a,m,b = (x.astype(np.int16) for x in ref[2*i:2*i+3])
            d = np.abs(a-b)
            moving = d>20
            if moving.mean()>.55 or np.abs(a-m).mean()>45 or np.abs(b-m).mean()>45:
                continue  # cut or flash
            y = out[k].astype(np.int16)
            # Suppress genuine motion by checking stable pixels against all three frames.
            stable = (d<8)&(np.abs(m-a)<8)
            damage.append(_damage(m,y,stable))
            # Held animation cels are valid repeats.
            # Rigid translation covers the midpoint with the union of the
            # endpoints, so requiring difference from BOTH ends emptied
            # the set and duplicates went undetected. Moving pixels with
            # difference from either end still discriminate: a duplicate
            # equals one endpoint, the true midpoint equals neither.
            dynamic = moving & ((np.abs(a-m)>6) | (np.abs(b-m)>6))
            if dynamic.sum()<max(64,d.size*.0005):
                continue
            # For noninteger ratios, compensate for the offset from the midpoint.
            offset = 2*(k/ratio-i)-1
            target = m[dynamic]+abs(offset)*((a if offset<0 else b)[dynamic]-m[dynamic])
            err = np.abs(y[dynamic]-target)
            motion.append(float(np.exp(-err.mean()/45)))
            repeats.append(float(min(np.abs(y[dynamic]-x[dynamic]).mean() for x in (a,b))<4))
    avg = lambda values: float(np.mean(values)) if values else None
    return Fidelity(avg(lines),avg(strokes),avg(motion),max(damage),avg(repeats))


def frames(path,w,h):
    raw = np.fromfile(path,dtype=np.uint8)
    return raw.reshape(-1,h,w)


def text_match(source, result):
    def clean(s):
        return "".join(c for c in unicodedata.normalize("NFKC",s).casefold() if c.isalnum())
    a,b = clean(source),clean(result)
    if len(a)<4:
        return None
    return SequenceMatcher(None,a,b,autojunk=False).ratio()


_OCR = r"""
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null=[Windows.Storage.Streams.IRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.SoftwareBitmap,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null=[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$null=[Windows.Media.Ocr.OcrResult,Windows.Foundation,ContentType=WindowsRuntime]
$method=([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation' + [char]96 + '1'
})[0]
function Read-WinRtResult($op,$type) {
    $task=$method.MakeGenericMethod($type).Invoke($null,@($op))
    $task.GetAwaiter().GetResult()
}
$langs=[Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | Select-Object -First 4
foreach ($lang in $langs) {
    $engine=[Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
    $texts=@()
    foreach($file in (Get-ChildItem -LiteralPath $env:CS_OCR_DIR -Filter 'ocr*.bmp' | Sort-Object Name)) {
        $sf=Read-WinRtResult ([Windows.Storage.StorageFile]::GetFileFromPathAsync($file.FullName)) ([Windows.Storage.StorageFile])
        $stream=Read-WinRtResult ($sf.OpenAsync(0)) ([Windows.Storage.Streams.IRandomAccessStream])
        $decoder=Read-WinRtResult ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bmp=Read-WinRtResult ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $r=Read-WinRtResult ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
        $texts+=$r.Text
        $bmp.Dispose()
        $stream.Dispose()
        if ($texts.Count -eq 1 -and $r.Text.Length -lt 4) {break}
    }
    if ($texts.Count -gt 1) {ConvertTo-Json -InputObject $texts -Compress}
}
"""


def ocr_scores(folder, pictures):
    if os.name != "nt" or len(pictures)<2:
        return None
    from PySide6.QtGui import QImage
    for i,frame in enumerate(pictures):
        h,w = frame.shape
        img = QImage(frame.data,w,h,w,QImage.Format.Format_Grayscale8)
        if not img.convertToFormat(QImage.Format.Format_RGB32).save(str(folder/f"ocr{i:02}.bmp")):
            return None
    shell = Path(os.environ["SystemRoot"])/"System32/WindowsPowerShell/v1.0/powershell.exe"
    cmd = [str(shell),"-NoProfile","-NonInteractive","-EncodedCommand",
           base64.b64encode(_OCR.encode("utf-16le")).decode("ascii")]
    try:
        raw = subprocess.check_output(cmd, env=dict(os.environ,CS_OCR_DIR=str(folder.resolve())),
                                      timeout=5,creationflags=CREATE_NO_WINDOW,stderr=subprocess.DEVNULL)
        rows = [json.loads(line) for line in raw.decode("utf8").splitlines() if line.strip()]
        rows = [row for row in rows if len(row)==len(pictures) and text_match(row[0],row[0]) is not None]
        if rows:
            row = max(rows,key=lambda r:len(r[0]))
            return [text_match(row[0],x) for x in row[1:]]
    except (ValueError,OSError,subprocess.SubprocessError):
        pass
    return None
