"""DirectShow input pin forwarding BFRC NV12 samples to Null Renderer.
Used by the diagnostic (file capture), the main-app probe (capped file
capture) and the main-app streaming encode (stdout pipe sink)."""
import ctypes as C
import uuid
import json
P,I,L,D=C.c_void_p,C.c_long,C.c_longlong,C.c_double
def guid(s):return uuid.UUID(s).bytes_le
UNKNOWN=guid('00000000-0000-0000-c000-000000000046')
PIN=guid('56a86891-0ad4-11ce-b03a-0020af0ba770')
MEM=guid('56a8689d-0ad4-11ce-b03a-0020af0ba770')
def invoke(ptr,idx,types,*args):
    fn=C.cast(ptr,C.POINTER(C.POINTER(P))).contents[idx]
    return C.WINFUNCTYPE(I,P,*types)(fn)(ptr,*args)

def validated_rate(samples,frame_bytes,total):
    if not samples or frame_bytes<=0 or total!=len(samples)*frame_bytes:
        raise ValueError('NV12 sample length mismatch')
    if any(size!=frame_bytes or start is None for start,stop,size in samples):
        raise ValueError('No sample timestamp or padded frame')
    pts=[s[0] for s in samples]
    if len(pts)<2 or any(a>=b for a,b in zip(pts,pts[1:])):
        raise ValueError('Missing or non-monotone timestamps')
    intervals=sorted(b-a for a,b in zip(pts,pts[1:]))
    median=intervals[len(intervals)//2]
    # Cadence, not span average: a few dropped frames in a short probe
    # (portrait 1080x1920 on RX 570: 58.62 span vs 60.00 cadence) must
    # not reject a graph that is actually interpolating at 60p.
    kept=[i for i in intervals if i<=median*1.5]
    return 1e7/(sum(kept)/len(kept))

class Capture:
    """Forward NV12 samples to a file (diagnostic/probe) or a binary sink
    (streaming encode: the child's stdout pipe). max_samples=None means
    unbounded streaming; a finite cap sets limit_reached instead of
    treating the stop as a delivery error, so a probe can take the first
    N frames of a long source and stop the graph deliberately."""
    def __init__(self,receiver,memory,path,log,sink=None,max_samples=180):
        self.log=log
        self.path=path
        self.fp=sink if sink is not None else path.open('xb')
        self.owns_fp=sink is None
        self.max_samples=max_samples
        self.limit_reached=False
        self.finished=False
        self.samples=[]
        self.count=0
        self.expected_size=None
        self.error=None
        self.refs=1
        self.keep=[]
        def reference(this):
            self.refs+=1
            return self.refs
        def release(this):
            self.refs-=1
            return self.refs
        def query(this,iid,result):
            dest=C.cast(result,C.POINTER(P))
            key=C.string_at(iid,16)
            dest[0]=self.pin if key in (UNKNOWN,PIN) else self.mem if key==MEM else None
            if not dest[0]:return -2147467262
            reference(this)
            return 0
        def receive(this,sample):
            try:
                if self.max_samples is not None and len(self.samples)>=self.max_samples:
                    self.limit_reached=True
                    return -2147467259
                data=P();start=L();stop=L()
                size=invoke(sample,11,())
                if size<=0 or size>64*1024*1024:raise ValueError(f'sample size {size}')
                if invoke(sample,3,(P,),C.byref(data))!=0 or not data.value:
                    raise ValueError('CPU readback unavailable')
                if size>invoke(sample,4,()):raise ValueError('sample exceeds buffer')
                rc=invoke(sample,5,(P,P),C.byref(start),C.byref(stop))
                if self.expected_size is not None and size!=self.expected_size:
                    raise ValueError(f'NV12 frame has {size} bytes, expected {self.expected_size}')
                if self.fp.write(C.string_at(data,size))!=size:
                    raise OSError('Short NV12 write')
                self.count+=1
                if self.path is not None:
                    self.samples.append((start.value if rc>=0 else None,stop.value if rc==0 else None,size))
                return invoke(memory,6,(P,),sample)
            except Exception as exc:
                self.error=str(exc)
                log(f'NV12 delivery error {exc}')
                return -2147467259
        def multiple(this,samples,n,done):
            count=C.cast(done,C.POINTER(I))
            count[0]=0
            for j in range(n):
                rc=receive(this,C.cast(samples,C.POINTER(P))[j])
                if rc:return rc
                count[0]+=1
            return 0
        def interface(ptr,types,override):
            funcs=[]
            for idx,sig in enumerate([ (P,P),(),(),*types ]):
                def forward(this,*args,k=idx,t=sig):
                    return invoke(ptr,k,t,*args)
                fn={0:query,1:reference,2:release,**override}.get(idx,forward)
                funcs.append(C.WINFUNCTYPE(I,P,*sig)(fn))
            vt=(P*len(funcs))(*(C.cast(f,P).value for f in funcs))
            obj=(P*1)(C.addressof(vt))
            self.keep.extend([funcs,vt,obj])
            return C.addressof(obj)
        self.pin=interface(receiver,[(P,P),(P,P),(),(P,),(P,),(P,),(P,),(P,),(P,),(P,),(P,P),(),(),(),(L,L,D)],{})
        self.mem=interface(memory,[(P,),(P,I),(P,),(P,),(P,I,P),()],{6:receive,7:multiple})
    def finish(self):
        if self.finished:return
        self.finished=True
        try:self.fp.flush()
        except (OSError,ValueError) as exc:self.error=str(exc)
        if self.owns_fp:self.fp.close()
        if self.path is not None:
            self.path.with_suffix('.json').write_text(json.dumps(self.samples),encoding='utf8')
            self.log('NV12 [start,stop,bytes] in 100 ns '+json.dumps(self.samples))
        else:
            self.log(f'NV12 streamed frames={self.count} limit_reached={self.limit_reached}')
