"""Source-resolution grid recovery shared by the preview, encoder and mpv."""
from pathlib import Path
import hashlib
import tempfile

# This code runs in the portable VapourSynth Python, not the PySide process.
_FILTER = r'''
import numpy as np

def _grid(y):
    # On 72-pixel tiles find runs of equally spaced, straight luma jumps.
    # A single border, a text baseline or ordinary texture is insufficient.
    h,w = y.shape
    field = np.zeros((h,w),np.uint8)
    if min(h,w) < 72:
        return field
    tiles = np.lib.stride_tricks.sliding_window_view(y,(72,72))[::24,::24]
    def axis_hits(axis):
        # Each 24-pixel stride shares the same sampling phase. Differentiate
        # once per scanline, then reuse the sums in overlapping tiles.
        profile = y if axis==-1 else y.T
        diff = np.abs(np.diff(profile[:len(profile)//3*3:3].astype(np.int16),axis=1))
        edge = (diff>=7)&(diff<=160)
        integral = np.zeros((len(edge)+1,edge.shape[1]),np.int32)
        np.cumsum(edge,axis=0,out=integral[1:])
        strength = integral[24::8]-integral[:-24:8]
        strength = np.lib.stride_tricks.sliding_window_view(strength,71,axis=1)[:,::24]
        if axis==-2:
            strength = strength.transpose(1,0,2)
        peaks = (strength>=7)&(strength>=np.roll(strength,1,axis=-1))&(strength>np.roll(strength,-1,axis=-1))
        return peaks
    xhits,yhits = axis_hits(-1),axis_hits(-2)
    candidates = (xhits.sum(-1)>=3)&(yhits.sum(-1)>=3)
    def periods(hits):
        pos = np.flatnonzero(hits)
        if len(pos)>12:
            return set()
        gaps = np.diff(pos)
        return {b for a,b,c in zip(gaps,gaps[1:],gaps[2:]) if 4<=b<=28 and max(a,b,c)-min(a,b,c)<=1} | {
            a for a,b in zip(gaps,gaps[1:]) if 16<=a<=28 and abs(a-b)<=1}
    for j,i in zip(*np.nonzero(candidates)):
        xs,ys = periods(xhits[j,i]),periods(yhits[j,i])
        if not any(abs(x-y)<=max(1,.18*x) for x in xs for y in ys):
            continue
        t = tiles[j,i].astype(np.int16)
        flat = (np.abs(t[1:,1:]-t[:-1,1:])<5)&(np.abs(t[1:,1:]-t[1:,:-1])<5)
        if flat.mean()>.39:
            field[j*24+14:j*24+58,i*24+14:i*24+58] = 255
    # Bridge small holes between verified neighboring tiles without growing the perimeter.
    for axis in (0,1):
        a = field if axis==0 else field.T
        for step in (4,8,16,24):
            a[step:-step] |= a[:-2*step] & a[2*step:]
    return field

def _temporal(source,backend,model):
    if source.num_frames < 3 or source.format.color_family!=vs.YUV:
        raise ValueError("Temporal restoration needs three or more YUV frames")
    w,h = source.width,source.height
    # Colour matrix/range from frame props, not a fixed 709 assumption:
    # 601 SD and 2020 HDR sources otherwise get wrong colours in the
    # restored region only.
    _props = source.get_frame(0).props
    _matrix = _props.get('_Matrix', 1)
    if _matrix not in (1, 4, 5, 6, 7, 9, 10):
        _matrix = 1
    _range = 'full' if _props.get('_ColorRange',1)==0 else 'limited'
    _color = {}
    if _matrix == 10:
        _tr = _props.get('_Transfer', 2)
        if _tr == 2:
            _tr = 14
        if _tr not in (14, 15):
            raise ValueError("Unsupported BT.2020 constant-luminance transfer")
        _color = dict(transfer_in=_tr, transfer=_tr)
    div = max(1,round(max(w,h)/800))
    sw,sh = max(48,w//div), max(48,h//div)
    gray = core.resize.Bilinear(source,sw,sh,format=vs.GRAY8)
    def locate(n,f):
        out = f.copy()
        a = _grid(np.asarray(f[0]))
        np.asarray(out[0])[:] = a
        out.props['CSArea'] = int(np.count_nonzero(a))
        return out
    mask = core.std.ModifyFrame(gray,clips=gray,selector=locate)
    radii = [d for d in (1,3,6) if source.num_frames>2*d]
    def shift(c,d):
        return c[d:]+c[-1]*d if d>0 else c[0]*(-d)+c[:d]
    # One RIFE graph serves all radii. FrameEval requests only the pair selected
    # for this frame. Frames without detected grids never request an inference.
    pairs = [shift(source,k) for d in radii for k in (-d,d)]
    pair_clip = core.std.Interleave(pairs)
    pw,ph = (-w)%32,(-h)%32
    rgb = core.resize.Bicubic(pair_clip,format=vs.RGBH,matrix_in=_matrix,range_in_s=_range,**_color)
    rgb = core.resize.Point(rgb,w+pw,h+ph,src_width=w+pw,src_height=h+ph)
    pred = RIFE(rgb,multi=2,model=model,backend=backend)
    pred = core.std.Crop(pred,right=pw,bottom=ph)
    pred = core.resize.Bicubic(pred,format=source.format.id,matrix=_matrix,range_s=_range,**_color)
    choices = [core.std.SelectEvery(pred,len(pairs)*2,4*i+1) for i in range(len(radii))]
    # Soften the original block values only where both neighbors are still obscured.
    base = core.resize.Bicubic(core.resize.Bilinear(source,max(16,w//(12*div)*2),max(16,h//(12*div)*2)),w,h)
    if globals().get("cs_restore",False):
        from vsmlrt import DPIR, DPIRModel
        import copy
        # Limit inference to a single small input. Keep native detail outside the confidence mask.
        k = min(1.,512/w,384/h)
        rw,rh = max(8,round(w*k/8)*8),max(8,round(h*k/8)*8)
        color = core.resize.Bilinear(source,rw,rh,format=vs.RGBH,matrix_in=_matrix,range_in_s=_range,**_color)
        clean = DPIR(color,strength=15,model=DPIRModel.drunet_deblocking_color,
                     backend=copy.deepcopy(backend))
        clean = core.resize.Bicubic(clean,w,h,format=source.format.id,matrix=_matrix,range_s=_range,**_color)
        base = core.std.Merge(base,clean,weight=.25)
        choices = [core.std.Merge(p,clean,weight=.08) for p in choices]
    rough = [core.std.Merge(base,p,weight=.22) for p in choices]
    def merge_prediction(p):
        # Reject implausible local changes by comparing low-frequency luminance.
        cw,ch = max(4,w//16),max(4,h//16)
        a = core.resize.Bilinear(source,cw,ch,format=vs.GRAY8)
        b = core.resize.Bilinear(p,cw,ch,format=vs.GRAY8)
        conf = core.std.Expr([a,b],expr='x y - abs 12 - 10 * 255 swap - 0 max 255 min')
        matte = core.std.Expr([mask,core.resize.Bilinear(conf,sw,sh)],expr='x y min')
        matte = core.resize.Bilinear(matte,max(4,sw//5),max(4,sh//5))
        matte = core.resize.Bilinear(matte,w,h,format=vs.GRAY8 if source.format.bits_per_sample==8 else
            core.query_video_format(vs.GRAY,source.format.sample_type,source.format.bits_per_sample,0,0).id,
            range_in_s='full',range_s='full')
        # first_plane=True: the matte's first plane masks ALL planes
        # (planes= is what would restrict processing). Chroma is merged
        # too; do not "fix" this into a luma-only merge.
        return core.std.MaskedMerge(source,p,matte,first_plane=True)
    restored = [merge_prediction(p) for p in choices]
    limited = [merge_prediction(p) for p in rough]
    tiny = core.resize.Bilinear(gray,64,36)
    offsets = [k for d in radii for k in (-d,d)]
    refs = [mask,tiny]+[shift(mask,k) for k in offsets]+[shift(tiny,k) for k in offsets]
    # Keep unique counts even when a downstream interpolator re-requests frames.
    modes = bytearray(source.num_frames) if source.num_frames < 5000000 and 'video_in' not in globals() else None
    counts = [0,0,0,0]
    def record(n, mode):
        if modes is not None and not modes[n]:
            modes[n] = mode
            counts[0] += 1
            counts[mode] += 1
            if counts[0]==source.num_frames or counts[0]%500==0 or n==source.num_frames-1:
                import sys
                print("CS_GRID",*counts,file=sys.stderr,flush=True)
    full = [core.std.SetFrameProps(p,CSMode=2) for p in restored]
    partial = [core.std.SetFrameProps(p,CSMode=3) for p in limited]
    def select(n,f):
        if not f[0].props['CSArea']:
            record(n,1)
            return source
        region = np.asarray(f[0][0])!=0
        center = np.asarray(f[1][0]).astype(np.int16)
        best = None
        for i,d in enumerate(radii):
            # Edge frames: shifted clips clamp to the edge frame, so the
            # first/last frames can still be restored instead of never.
            pass
            idx = 2+2*i
            delta = max(np.abs(center-np.asarray(q[0])).mean() for q in f[idx+len(offsets):idx+len(offsets)+2])
            if delta>25:
                break
            coverage = [np.asarray(q[0])[region].mean()/255 for q in f[idx:idx+2]]
            cost = max(coverage)+delta/120+d*.018
            if best is None or cost<best[0]:
                best = (cost,i,max(coverage))
            if max(coverage)<.10:
                break
        if best is None:
            record(n,1)
            return source
        _,i,blocked = best
        record(n,2 if blocked<.35 else 3)
        return full[i] if blocked<.35 else partial[i]
    return core.std.FrameEval(source,eval=select,prop_src=refs),mask
'''


def filter_script(backend, version, restore=False):
    return f"cs_restore={bool(restore)}\n" + _FILTER + f"\nclip, cs_mask = _temporal(clip,{backend},RIFEModel.v{version.replace('.', '_')})\n"


def source_script(ep, path, backend, version, preview=None, tenbit=False, restore=False):
    vsdir = ep.vspipe.parent
    path = Path(path).resolve()
    key = hashlib.sha256(f"{path}|{path.stat().st_mtime_ns}|{path.stat().st_size}".encode()).hexdigest()[:24]
    index = Path(tempfile.gettempdir())/f"celscale_ffindex_{key}.ffindex"
    code = "import vapoursynth as vs\nfrom vsmlrt import RIFE, RIFEModel, BackendV2\ncore=vs.core\n"
    for name in ("akarin.dll","*ffms2*.dll"):
        if "ffms2" in name and ep.vs_source_plugin in ("bs","lsmas"):
            continue
        dll = next((p for p in vsdir.rglob(name) if "win32" not in str(p) and "x86" not in str(p)),None)
        if dll:
            code += f"core.std.LoadPlugin({str(dll)!r})\n"
    if ep.vs_source_plugin=="bs":
        code += f"clip=core.bs.VideoSource(source={str(path)!r})\n"
    elif ep.vs_source_plugin=="lsmas":
        code += f"clip=core.lsmas.LWLibavSource(source={str(path)!r},cache=0)\n"
    else:
        code += f"clip=core.ffms2.Source(source={str(path)!r},cachefile={str(index)!r})\n"
    code += "original=clip\n"+filter_script(backend,version,restore)
    if preview is not None:
        frame,scan = preview
        code += f"""
import sys
n = min(original.num_frames-1,max(0,{int(frame)}))
area = cs_mask.get_frame(n).props['CSArea']
if {bool(scan)}:
    for k in range(n,min(n+120,original.num_frames),4):
        a = cs_mask.get_frame(k).props['CSArea']
        if a>area:
            n,area = k,a
        if area>cs_mask.width*cs_mask.height*.02:
            break
before = original.get_frame(n)
after = clip.get_frame(n)
delta = np.abs(np.asarray(before[0]).astype(np.int32)-np.asarray(after[0]))
changed = np.count_nonzero(delta >= 2**(before.format.bits_per_sample-7))
print('CS_PREVIEW',n,area,cs_mask.width*cs_mask.height,changed,delta.size,after.props.get('CSMode',1),file=sys.stderr,flush=True)
clip=original[n]+clip[n]
"""
    code += "core.resize.Bicubic(clip,format=vs.YUV420P"+("10" if tenbit else "8")+").set_output()\n"
    return code
