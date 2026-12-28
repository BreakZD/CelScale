"""Build a private DirectShow graph ending at BFRC's open video output pin."""
import ctypes as C
from pathlib import Path
import subprocess
import sys
import uuid


def registered_filters():
    import winreg
    with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, "CLSID") as classes:
        for i in range(winreg.QueryInfoKey(classes)[0]):
            key = winreg.EnumKey(classes, i)
            try:
                path = winreg.QueryValue(classes, key + "\\InprocServer32").strip('"')
            except (OSError, AttributeError):
                continue
            if Path(path).name.lower() in ("blueskyfrc64.dll", "blueskyfrc.dll") and Path(path).is_file():
                try:
                    uuid.UUID(key)
                    name=winreg.QueryValue(classes,key) or ""
                except (OSError,ValueError):
                    name=""
                yield key,path,name


def select_filter(candidates,create,pins,log):
    failures=[]
    for cls,path,name in candidates:
        log(f"BFRC {cls} {path} name={name}")
        try:
            filt=create(cls,"56a86895-0ad4-11ce-b03a-0020af0ba770")
            ins=list(pins(filt,0))
            outs=list(pins(filt,1))
            log(f"{cls} IBaseFilter input={len(ins)} output={len(outs)}")
            if ins and outs:
                log(f"Selected {cls}")
                return filt
            failures.append(cls)
        except (OSError,ValueError) as e:
            code=getattr(e,"winerror",None)
            hr=f"0x{code & 0xffffffff:08X}" if code is not None else ""
            log(f"{cls} rejected {hr} {e}")
            failures.append(cls)
    if failures:
        raise RuntimeError("No usable BFRC IBaseFilter: "+", ".join(failures))
    raise RuntimeError("BFRC 64-bit DirectShow registration missing. Register via BlueskyFRCUtil.")


def build(source, dest, log, filter_id=None, bridge="direct", max_frames=None, wait_ms=15000):
    """Run only inside the isolated child. No changes to filter registration/merit."""
    P, W, U = C.c_void_p, C.c_wchar_p, C.c_uint32
    ole = C.OleDLL("ole32")
    refs = []

    def guid(value):
        return C.create_string_buffer(uuid.UUID(value).bytes_le, 16)

    def call(obj, slot, types=(), *args):
        address = C.cast(obj, C.POINTER(C.POINTER(P))).contents[slot]
        hr = C.WINFUNCTYPE(C.c_long, P, *types)(address)(obj, *args)
        if hr < 0:
            raise OSError("COM slot %d HRESULT 0x%08X" % (slot, hr & 0xffffffff))
        return hr

    def ref():
        p = P()
        refs.append(p)
        return p

    def create(cls, iid):
        p = ref()
        hr = ole.CoCreateInstance(guid(cls), None, 1, guid(iid), C.byref(p))
        if hr < 0 or not p.value:
            exc = OSError("CoCreateInstance %s HRESULT 0x%08X" % (cls, hr & 0xffffffff))
            exc.winerror = hr
            raise exc
        return p

    def pins(filt, direction):
        enum = ref()
        call(filt, 10, (P,), C.byref(enum))
        while True:
            pin, d = ref(), U()
            if call(enum, 3, (U,P,P), 1, C.byref(pin), None):
                break
            call(pin, 9, (P,), C.byref(d))
            if d.value == direction:
                yield pin

    ole.CoInitializeEx(None, 2)
    try:
        graph = create("e436ebb3-524f-11ce-9f53-0020af0ba770", "56a868a9-0ad4-11ce-b03a-0020af0ba770")
        candidates=[(filter_id,"test","control")] if filter_id else list(registered_filters())
        log("Registered candidates="+str(len(candidates)))
        filt=select_filter(candidates,create,pins,log)
        src = ref()
        call(graph, 14, (W,W,P), str(source), "Source", C.byref(src))
        call(graph, 3, (P,W), filt, "BFRC")
        for output in pins(src, 1):
            for inp in pins(filt, 0):
                try:
                    call(graph, 11, (P,P), output, inp)
                except OSError as e:
                    log(str(e))
                    continue
                break
            else:
                continue
            break
        else:
            raise RuntimeError("No video path from source through decoder to BFRC")
        if not list(pins(filt, 1)):
            raise RuntimeError("No output pin")
        log("Source -> BFRC connected")
        pin=next(pins(filt,1))
        class MediaType(C.Structure):
            _fields_=[("major",C.c_ubyte*16),("sub",C.c_ubyte*16),
                      ("fixed",U),("temporal",U),("sample",U),("fmt",C.c_ubyte*16),
                      ("unk",P),("length",U),("block",P)]
        negotiated={}
        def formats(pin,receiver=None):
            enum=ref()
            call(pin,12,(P,),C.byref(enum))
            for _ in range(12):
                mt=P()
                if call(enum,3,(U,P,P),1,C.byref(mt),None):break
                data=MediaType.from_address(mt.value)
                try:
                    sub=uuid.UUID(bytes_le=bytes(data.sub))
                    fmt=uuid.UUID(bytes_le=bytes(data.fmt))
                    log(f"Output subtype {sub} format={fmt} bytes={data.sample} format_size={data.length}")
                    if data.block and data.length>=88:
                        log("Format header "+C.string_at(data.block,min(data.length,112)).hex())
                    if bridge in ("nv12","stream") and str(sub)!="3231564e-0000-0010-8000-00aa00389b71":
                        continue
                    if receiver:
                        try:
                            log(f"QueryAccept={call(receiver,11,(P,),mt)}")
                            call(graph,7,(P,P,P),pin,receiver,mt)
                            log("Explicit type accepted")
                            # Record the negotiated geometry: the parent
                            # must not assume source dimensions (decoder
                            # crop / rotation / padding would corrupt
                            # the rawvideo frame size).
                            try:
                                raw=C.string_at(data.block,data.length)
                                # VIDEOINFOHEADER2 (112B): AvgTimePerFrame
                                # at 40, BITMAPINFOHEADER at 72, width/height
                                # at 76/80. VIDEOINFOHEADER (88B): avg at 40,
                                # header at 48, width/height at 52/56.
                                # Verified against the RX 570 log header:
                                # avg=208333 (48fps), 1280x720.
                                import struct
                                if str(fmt)=="f72a76a0-eb0a-11d0-ace4-0000c0cc16ba":
                                    avg_off, wh_off = 40, 76
                                else:
                                    avg_off, wh_off = 40, 52
                                width,height=struct.unpack_from("<ii",raw,wh_off)
                                avg=struct.unpack_from("<q",raw,avg_off)[0]
                                negotiated.update(width=abs(width),height=abs(height),
                                                  avg_time_100ns=avg,subtype=str(sub))
                                log(f"Negotiated {abs(width)}x{abs(height)} avg_time={avg}")
                            except Exception as exc:
                                log(f"Negotiated format parse failed: {exc}")
                            return True
                        except OSError as exc:
                            log("Explicit type negotiation: "+str(exc))
                finally:
                    if data.unk:call(P(data.unk),2)
                    if data.block:ole.CoTaskMemFree(P(data.block))
                    ole.CoTaskMemFree(mt)
            return False
        formats(pin)
        if bridge in ("capture","nv12","stream"):
            # Capture the negotiated media type with no AviSynth or forced rate.
            def query(obj,iid):
                out=ref()
                call(obj,0,(P,P),guid(iid),C.byref(out))
                return out
            def add(cls,name):
                obj=create(cls,"56a86895-0ad4-11ce-b03a-0020af0ba770")
                call(graph,3,(P,W),obj,name)
                return obj
            capture=None
            if bridge in ("nv12","stream"):
                from celscale_nv12 import Capture
                renderer=add("c1f400a4-3f08-11d3-9f0b-006008039e37","Null Renderer")
                receiver=next(pins(renderer,0))
                mem=query(receiver,"56a8689d-0ad4-11ce-b03a-0020af0ba770")
                if bridge=="stream":
                    # Raw NV12 to stdout; all logging goes to graph.log.
                    capture=Capture(receiver,mem,None,log,sink=sys.stdout.buffer,
                                    max_samples=None)
                else:
                    capture=Capture(receiver,mem,dest.with_name("capture.nv12"),log,
                                    max_samples=max_frames if max_frames else 180)
                if not formats(pin,P(capture.pin)):
                    capture.finish()
                    raise RuntimeError("BFRC NV12 to renderer rejected")
                if not negotiated or min(negotiated["width"], negotiated["height"])<2:
                    capture.finish()
                    raise ValueError("Invalid NV12 geometry")
                if negotiated:
                    capture.expected_size=negotiated["width"]*negotiated["height"]*3//2
                    import json as _json
                    expected=dest.parent/"expected.json"
                    if bridge=="stream" and expected.is_file():
                        dims=_json.loads(expected.read_text(encoding="utf8"))
                        if dims != [negotiated["width"],negotiated["height"]]:
                            capture.finish()
                            raise ValueError("NV12 geometry changed after probe")
                    (dest.parent/"graph.json").write_text(_json.dumps(negotiated),encoding="utf-8")
                log("Direct NV12 -> sample capture -> Null Renderer")
            else:
                mux=add("e2510970-f137-11ce-8b67-00aa00a3f1a6","AVI Mux")
                writer=add("8596e5f0-0da5-11d0-bd21-00a0c911ce86","File Writer")
                sink=query(writer,"a2104830-7c70-11cf-8bce-00aa00a3f1a6")
                target=dest.with_name("capture.avi")
                if target.exists():raise FileExistsError(target)
                call(sink,3,(W,P),str(target),None)
                receiver=next(pins(mux,0))
                if not formats(pin,receiver):
                    call(graph,7,(P,P,P),pin,receiver,None)
                log("Direct output -> AVI mux connected")
                call(graph,11,(P,P),next(pins(mux,1)),next(pins(writer,0)))
            ctl=query(graph,"56a868b1-0ad4-11ce-b03a-0020af0ba770")
            evt=query(graph,"56a868b6-0ad4-11ce-b03a-0020af0ba770")
            code=U()
            try:
                call(ctl,7,())
                # Wait in slices so a capped probe can stop as soon as the
                # frame limit is reached instead of waiting out the source.
                waited=0
                while True:
                    slice_ms=250 if capture is not None and capture.max_samples else wait_ms
                    try:
                        call(evt,9,(U,P),slice_ms,C.byref(code))
                    except OSError as exc:
                        # IMediaEvent::WaitForCompletion returns E_ABORT
                        # (0x80004004) when the slice times out; that is
                        # the normal capped-probe path, not a failure.
                        if "0x80004004" not in str(exc):
                            raise
                        code.value=0
                    waited+=slice_ms
                    if code.value==1:break
                    if capture is not None and capture.limit_reached:
                        log(f"Capture frame limit reached ({capture.max_samples})")
                        break
                    if waited>=wait_ms:break
                log(f"Capture event {code.value}")
                if code.value!=1 and not (capture is not None and capture.limit_reached):
                    raise RuntimeError("Graph did not complete")
            finally:
                try:call(ctl,9,())
                finally:
                    if capture:capture.finish()
            if capture and (capture.error or capture.count==0):
                raise OSError(capture.error or "No NV12 samples received")
            return
        if bridge!="direct":
            cls={"rgb":"1643e180-90f5-11ce-97d5-00aa0055595a",
                 "grab":"c1f400a0-3f08-11d3-9f0b-006008039e37"}[bridge]
            conv=create(cls,"56a86895-0ad4-11ce-b03a-0020af0ba770")
            call(graph,3,(P,W),conv,bridge)
            call(graph,11,(P,P),pin,next(pins(conv,0)))
            log("BFRC connected to "+bridge)
            formats(next(pins(conv,1)))
        storage, stream, persist = ref(), ref(), ref()
        ole.StgCreateDocfile(W(str(dest)), U(0x1012), 0, C.byref(storage))
        call(storage, 3, (W,U,U,U,P), "ActiveMovieGraph", 0x1012, 0, 0, C.byref(stream))
        call(graph, 0, (P,P), guid("00000109-0000-0000-c000-000000000046"), C.byref(persist))
        call(persist, 6, (P,U), stream, 1)
        call(stream, 8, (U,), 0)
        call(storage, 9, (U,), 0)
        log("Graph persisted")
    finally:
        for p in reversed(refs):
            if p.value:
                call(p, 2)
        ole.CoUninitialize()


def motion_check(raw, source_rate, rate, log):
    """Reject repeated frames on moving samples. Static footage is inconclusive."""
    size = 96*54
    if len(raw)%size or len(raw)<size*12 or rate<=source_rate or source_rate<=0:
        return False
    frames = [raw[i:i+size] for i in range(0,len(raw),size)]
    diffs = [sum(abs(x-y) for x,y in zip(a,b))/size for a,b in zip(frames,frames[1:])]
    moving = sum(v>.12 for v in diffs)
    minimum = len(diffs)*source_rate/rate + 1
    log(f"motion {moving}/{len(diffs)}, duplicate ceiling={minimum:.2f}, MAD="+
        ",".join(f"{v:.3f}" for v in diffs))
    if moving <= len(diffs)*.12:
        return None
    return moving > minimum


def child():
    if len(sys.argv) not in (3,4,5) or sys.argv[1] != "--cs-build-graph":
        return 2
    import traceback
    bridge=sys.argv[3] if len(sys.argv)>=4 else "direct"
    max_frames=int(sys.argv[4]) if len(sys.argv)==5 else None
    # Streaming a whole film takes far longer than a probe capture; the
    # parent owns cancellation by terminating this child.
    wait_ms=6*3600*1000 if bridge=="stream" else 120000
    # Output is confined to the private job directory, using fixed names.
    # In stream mode stdout carries raw NV12 only; logs go to graph.log.
    with open("graph.log","x",encoding="utf-8") as f:
        if bridge!="stream" and Path("video.grf").exists():return 2
        try:
            build(Path(sys.argv[2]), Path.cwd()/"video.grf", lambda s: print(s,file=f,flush=True),
                  bridge=bridge,max_frames=max_frames,wait_ms=wait_ms)
            return 0
        except Exception:
            traceback.print_exc(file=f)
            return 1


def _child_cmd(src, bridge, max_frames=None):
    cmd = [sys.executable]
    if not getattr(sys, "frozen", False):
        cmd.append(str(Path(__file__).resolve()))
    cmd += ["--cs-build-graph", str(Path(src).resolve()), bridge]
    if max_frames:
        cmd.append(str(int(max_frames)))
    return cmd


def explicit_graph(src, folder, log, bridge="direct", timeout=30, max_frames=None):
    folder = Path(folder).resolve()
    try:
        result = subprocess.run(_child_cmd(src, bridge, max_frames),
                                cwd=folder, timeout=timeout,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        report = folder/"graph.log"
        if report.exists():
            log(report.read_text(encoding="utf8").strip())
        dest = folder/("capture.nv12" if bridge=="nv12" else "capture.avi" if bridge=="capture" else "video.grf")
        if result.returncode==0 and dest.is_file() and dest.stat().st_size:
            return dest
        log(f"graph worker exit={result.returncode}")
    except (OSError, subprocess.TimeoutExpired) as exc:
        log(str(exc))
    return None


if __name__ == "__main__":
    sys.exit(child())


def stream_process(src, folder):
    """Start the BFRC graph child streaming raw NV12 on stdout.

    The caller owns the process: read proc.stdout to EOF, then check
    proc.returncode and read folder/graph.log for the graph record.
    Terminate the process to cancel. Frame size/rate must already have
    been established by a capped probe capture of the same source.
    """
    folder = Path(folder).resolve()
    return subprocess.Popen(_child_cmd(src, "stream"), cwd=folder,
                            stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
