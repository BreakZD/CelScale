"""Read-only CelScale engine diagnostics. Python standard library only."""
import concurrent.futures as futures
import csv, json, os, queue, re, subprocess as sp, sys, tempfile, threading, time, traceback, zipfile
from pathlib import Path
from fractions import Fraction
from datetime import datetime

BASE = Path(sys.executable if getattr(sys,'frozen',False) else __file__).resolve().parent
HIDE = getattr(sp,'CREATE_NO_WINDOW',0)
class Stop(Exception): pass

def discover(base):
    roots=[base/'app/bin',base/'bin']
    cfg=base/'app/engine-source.txt'
    if cfg.is_file():
        shared=Path(cfg.read_text(encoding='utf-8-sig').strip())
        if shared.is_absolute():roots.append(shared)
    wanted={'ff':['ffmpeg.exe'],'fp':['ffprobe.exe'],'vce':['vceencc64.exe','vceencc.exe'],
            'avs':['avisynth.dll'],'dss':['directshowsource.dll'],'bfrc':['blueskyfrc64.dll']}
    result={}
    for root in roots:
        if not root.is_dir():continue
        for folder,dirs,files in os.walk(root):
            dirs[:]=sorted(x for x in dirs if x.lower() not in {'x86','win32','32bit','__pycache__'})
            names={f.lower():Path(folder)/f for f in files}
            for k,options in wanted.items():
                for item in options:
                    if item in names:result.setdefault(k,names[item])
    for k,items in wanted.items():
        for item in items:
            if (base/item).is_file():result.setdefault(k,base/item)
    sysavs=Path(os.environ.get('SystemRoot',r'C:\Windows'))/'System32/AviSynth.dll'
    if sysavs.is_file():result.setdefault('avs',sysavs)
    return result

def rate(s):
    try:return float(Fraction(str(s)))
    except (ValueError,ZeroDivisionError):return 0.

def marker_source(size,hz):
    # Normalize to 480x270 for scoring. A marker moves 6 pixels per input frame.
    w=size*16//9
    return (f"testsrc2=size={w}x{size}:rate={hz}:duration=2,"
            f"drawbox=x=0:y=0:w=iw:h=ih/4:color=black:t=fill[bg];"
            f"color=white:size={w//12}x{size//9}:rate={hz}:duration=2[fg];"
            f"[bg][fg]overlay=x='({w}/480)*(20+6*(n-1))':y={size//18}:shortest=1")


def marker_check(data,hz,log,out_fps=None):
    stride=480*270
    if len(data)%stride:return False
    positions=[]
    for i in range(0,len(data),stride):
        row=data[i+30*480:i+31*480]
        xs=[x for x,v in enumerate(row) if v>150]
        positions.append(round(sum(xs)/len(xs),2) if 30<=len(xs)<=48 else None)
    out_fps=out_fps or hz*2
    log("marker centers="+json.dumps(positions))
    # The marker walks off the right edge on clips longer than ~3s
    # (T46 4s: visible 142/192, then null). Judge only the visible
    # prefix; interior gaps still count against the score.
    if hz<=0 or out_fps<=hz:return False
    # Only excuse the tail once the moving box has reached the right edge.
    while positions and positions[-1] is None and 39.5+6*(len(positions)-1)*hz/out_fps>=459:
        positions.pop()
    if len(positions)<48 or positions[0] is None:return False
    origin=positions[0]
    if abs(origin-39.5)>2:return False
    eligible=hit=good=0
    for i,pos in enumerate(positions):
        phase=i*hz/out_fps
        between=abs(phase-round(phase))>=.39
        eligible+=between
        if pos is None:continue
        if abs(pos-origin-6*phase)<1.6:
            good+=1
            if between and abs((pos-origin)/6-round((pos-origin)/6))>.23:hit+=1
    log(f"marker linear={good}/{len(positions)} interpolated={hit}/{eligible}")
    return good>=.8*len(positions) and hit>=.65*eligible


class Diagnostic:
    def __init__(self,base,source,offset,parallel,post,cancel):
        self.base,self.source,self.offset=base,source,offset
        self.workers=2 if parallel else 1
        self.post,self.cancel=post,cancel
        self.lock=threading.Lock()
        self.rows=[]; self.active={}; self.env=os.environ.copy()
        name=datetime.now().strftime('AMD_%Y%m%d_%H%M%S_%f')
        for parent in (base/'app/logs',Path.home()/'CelScaleLogs'):
            try:
                self.root=parent/name
                self.root.mkdir(parents=True)
                break
            except OSError:
                if parent.name=='CelScaleLogs':raise
        self.report=self.root.with_suffix('.zip')
        self.redact=[(str(source),'[INPUT]')] if source else []
        self.redact += [(str(Path.home()),'[USER]')]
    def clean(self,s):
        for key,replacement in self.redact:
            for path in (key,key.replace('\\','/')):
                s=re.sub(re.escape(path),replacement,s,flags=re.I)
        return s
    def log(self,txt):
        with self.lock:
            with (self.root/'diagnostic.log').open('a',encoding='utf-8') as f:
                print(datetime.now().isoformat(timespec='milliseconds'),self.clean(str(txt)),file=f)
    def run(self,key,cmd,timeout=35):
        if self.cancel.is_set():raise Stop()
        cmd=list(map(str,cmd))
        self.log(f'[{key}] START '+sp.list2cmdline(cmd))
        t=time.monotonic()
        with sp.Popen(cmd,stdout=sp.PIPE,stderr=sp.STDOUT,stdin=sp.DEVNULL,env=self.env,
                      creationflags=HIDE,cwd=self.tmp) as proc:
            why=''
            while True:
                try:
                    data=proc.communicate(timeout=.2)[0]
                    break
                except sp.TimeoutExpired:
                    if self.cancel.is_set() or time.monotonic()-t>timeout:
                        why='STOP' if self.cancel.is_set() else 'TIMEOUT'
                        proc.kill()
                        data=proc.communicate()[0]
                        break
            try:out=data.decode('utf-8')
            except UnicodeError:out=data.decode('mbcs',errors='replace')
            self.log(f'[{key}] END rc={proc.returncode} {why} {time.monotonic()-t:.3f}s\n'+out)
            if why=='STOP':raise Stop()
            return (-1 if why else proc.returncode),out
    def probe(self,key,path,full=False):
        rc,out=self.run(key,[self.ep['fp'],'-v','error','-select_streams','v:0',
                 *(['-count_frames'] if full else []),'-show_entries',
                 'stream=codec_name,width,height,avg_frame_rate,r_frame_rate,pix_fmt,nb_read_frames,duration:format=duration',
                 '-of','json',path])
        if rc:raise ValueError('ffprobe 실패')
        obj=json.loads(out)
        st=obj['streams'][0]
        st['fps']=rate(st.get('avg_frame_rate')) or rate(st.get('r_frame_rate'))
        st['seconds']=rate(obj.get('format',{}).get('duration')) or rate(st.get('duration'))
        return st
    def prepare(self):
        self.ep=discover(self.base)
        self.redact.insert(0,(str(self.tmp),"[TEMP]"))
        self.log(f'CelScale AMD Diagnostic 1.10 | workers={self.workers} | offset={self.offset} | engines={self.ep}')
        if not {'ff','fp'}<=self.ep.keys():
            raise RuntimeError('FFmpeg와 FFprobe가 필요합니다. CelScale.exe와 같은 폴더에서 실행하세요.')
        if 'avs' in self.ep:self.env['PATH']=str(self.ep['avs'].parent)+os.pathsep+self.env['PATH']
        self.ff=[self.ep['ff'],'-nostdin','-y','-hide_banner','-loglevel','warning']
        queries=[[self.ep['ff'],'-version'],[self.ep['ff'],'-hide_banner','-encoders'],
                 [self.ep['ff'],'-hide_banner','-demuxers']]
        if 'vce' in self.ep:
            queries.extend([[self.ep['vce'],arg] for arg in ('--version','--check-device','--check-hw','--help')])
        powershell=Path(os.environ.get('SystemRoot',r'C:\Windows'))/'System32/WindowsPowerShell/v1.0/powershell.exe'
        if powershell.exists():
            queries.append([powershell,'-NoProfile','-NonInteractive','-Command',
                '[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,VideoProcessor | ConvertTo-Json'])
        with futures.ThreadPoolExecutor(2) as pool:
            outputs=list(pool.map(lambda cmd:self.run('inventory',cmd,20),queries))
        import hashlib,platform
        self.log(f"OS={platform.platform()} arch={platform.machine()} python={platform.python_version()}")
        for label,path in self.ep.items():
            try:
                with path.open("rb") as handle:
                    digest=hashlib.file_digest(handle,"sha256").hexdigest()
                self.log(f"{label} bytes={path.stat().st_size} sha256={digest}")
            except OSError as ex:self.log(str(ex))
        self.encoders=outputs[1][1]
        self.hasavs='avisynth' in outputs[2][1].lower()
        self.clip=self.tmp/'sample.mp4'
        if self.source:
            st=self.probe('input',self.source)
            if st['seconds'] and self.offset>=st['seconds']:raise ValueError('시작 시점이 영상 길이보다 깁니다.')
            inp=['-ss',str(self.offset),'-i',self.source]
        else:
            inp=['-f','lavfi','-i','testsrc2=size=1920x1080:rate=30:duration=2']
        rc,_=self.run('sample',self.ff+inp+['-t','2','-map','0:v:0','-an','-sn','-dn','-vf',
            'scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p','-c:v','libx264','-preset','veryfast','-crf','16',self.clip])
        if rc:raise RuntimeError('2초 샘플 생성 실패')
        st=self.probe('sample',self.clip,True)
        self.count=int(st['nb_read_frames']);self.fps=st['fps']
        if self.count<8 or not self.fps:raise ValueError('시험 구간이 너무 짧습니다.')
        self.portrait=st['height']>st['width']
        self.post('line',f"샘플 {st['width']}×{st['height']} · {self.fps:.3f} fps · {self.count}프레임")
        self.post('line','기존 엔진  '+' / '.join(self.ep))
    def cases(self):
        # A codec, depth, size and device are changed separately.
        jobs=[('CPU 대조군','cpu',None,'h264',8,720,False,False)]
        for mode in ('utf8','legacy'):
            jobs.append(('BFRC '+mode,mode,None,'-',0,0,False,False))
        for codec,depth in [('h264',8),('hevc',8),('hevc',10)]:
            jobs.append((f'FFmpeg AMF {codec} {depth}bit','amf',None,codec,depth,1080,False,False))
        for dev in (0,1):
            for size,codec,depth,frc,raw in [
              (720,'h264',8,False,False),(1080,'h264',8,False,False),
              (1080,'hevc',8,False,False),(1080,'hevc',10,False,False),
              (1080,'hevc',8,True,False),(1080,'hevc',10,True,False),
              (2160,'hevc',8,False,False),(2160,'hevc',10,False,False),
              (2160,'hevc',8,True,False),(2160,'hevc',10,True,False),
              (2160,'hevc',10,True,True),(1080,'h264',8,True,False)]:
                title=f"VCE {dev} · {size}p {codec} {depth}bit"+(' FRC' if frc else '')+(' RAW' if raw else '')
                jobs.append((title,'vce',dev,codec,depth,size,frc,raw))
        jobs.append(('4K 60 CPU 대조군','control',None,'h264',8,2160,False,False))
        for dev in (0,1):
            for size in (720,1080,2160):
                for codec in ('h264','hevc'):
                    jobs.append((f'VCE {dev} · {size}p60 {codec} Y4M','split',dev,codec,8,size,False,False))
        for hz,size in ((24,720),(30,1080)):
            jobs.append((f"BFRC DirectShow {size}p{hz} → VCE","graph",None,"hevc",8,size,False,False))
        # Main-app pipeline shape: BFRC interpolation, then upscale, then
        # encode at a target size; and the unbounded NV12 stream the main
        # app uses for a whole film (10 s here, past the 180-frame probe cap).
        jobs.append(("BFRC 720p24→1080p48 업스케일·목표용량","bfrc_upscale",None,"hevc",8,1080,False,False))
        jobs.append(("BFRC NV12 스트림 720p24 10초","bfrc_stream",None,"hevc",8,720,False,False))
        return jobs
    def avs(self,key,mode):
        if not self.hasavs:return 'SKIP','FFmpeg AviSynth 미지원'
        if 'avs' not in self.ep:return 'SKIP','AviSynth.dll 없음'
        lines=[]
        if 'dss' in self.ep:lines.append('LoadPlugin("'+str(self.ep['dss'])+'")')
        lines.append('DirectShowSource("sample.mp4",audio=false,timeout=12000'+(',utf8=true' if mode=='utf8' else '')+')')
        script=self.tmp/(key+'.avs')
        source='\n'.join(lines)
        enc='utf8' if mode=='utf8' else 'mbcs'
        if source.encode(enc,'replace').decode(enc)!=source:return 'SKIP','경로 문자셋 미지원'
        script.write_text(source,encoding=enc)
        self.log(f'[{key}] {source}')
        hashes=self.tmp/(key+'.md5')
        rc,text=self.run(key,[self.ep['ff'],'-y','-hide_banner','-f','avisynth','-i',script,
             '-an','-vf','scale=320:180,format=gray','-f','framemd5',hashes],25)
        if rc:return 'FAIL','DirectShow 그래프 열기 또는 디코딩 실패'
        frames=[l.rsplit(',',1)[-1].strip() for l in hashes.read_text().splitlines() if l and not l.startswith('#')]
        self.log(f"[{key}] frame hashes="+",".join(frames))
        diff=sum(a!=b for a,b in zip(frames,frames[1:]))
        fps=len(frames)*self.fps/self.count
        note=f'입력 {self.fps:.2f} → {fps:.2f} fps, {len(frames)}프레임, 연속 변화 {diff}'
        if diff==0:return 'FAIL',note+' · 정지 화면, 원본 및 디코더 대조 필요'
        if len(frames)<=self.count+2:return 'FAIL',note+' · 보간 증가 없음'
        return ('CHECK' if diff<=self.count else 'PASS'),note+' · 필터 이름 별도 확인'
    def graph_test(self,key,size):

        hz=24 if size==720 else 30
        work=self.tmp/key
        work.mkdir()
        clip=work/"source.mp4"
        rc,_=self.run(key,self.ff+["-f","lavfi","-i",marker_source(size,hz),
                                   "-c:v","libx264","-preset","veryfast","-pix_fmt","yuv420p",clip])
        if rc:return "FAIL","패턴 생성 실패"
        log=lambda msg:self.log(f"[{key}] {msg}")
        from celscale_bfrc import explicit_graph
        import shutil
        if shutil.disk_usage(work).free<2*1024**3:return "SKIP","2 GB free space required"
        for mode in ("compressed","raw"):
            folder=work/mode
            folder.mkdir()
            src=clip
            if mode=="raw":
                src=folder/"source.avi"
                rc,_=self.run(key,self.ff+["-i",clip,"-pix_fmt","nv12","-c:v","rawvideo","-vtag","NV12",src])
                if rc:continue
            for bridge in ("nv12","capture"):
                dest=folder/bridge
                dest.mkdir()
                log(f"Direct capture {mode} via {bridge}")
                graph=explicit_graph(src,dest,log,bridge)
                if not graph:continue
                try:
                    result=self.verify_capture(key,size,dest,graph,log,hz)
                    log(str(result))
                    if result[0]=="PASS":return result
                    if result[0]=="CHECK":return result
                except (OSError,ValueError,KeyError) as exc:
                    log(f"Capture validation: {exc}")
                finally:graph.unlink(missing_ok=True)
        return "FAIL","BFRC NV12 capture or downstream validation failed"

    def verify_capture(self,key,size,work,graph,log,hz):
        from celscale_bfrc import motion_check
        if graph.suffix==".nv12":
            from celscale_nv12 import validated_rate
            w=size*16//9
            samples=json.loads(graph.with_suffix(".json").read_text(encoding="utf8"))
            fps=validated_rate(samples,w*size*3//2,graph.stat().st_size)
            log(f"NV12 delivery: {w}x{size} frames={len(samples)} timestamp fps={fps:.5f}")
            if abs(fps-hz*2)>.2:return "FAIL",f"BFRC measured {fps:.3f} fps (expected {hz*2})"
            input_args=["-f","rawvideo","-pixel_format","nv12","-video_size",f"{w}x{size}",
                        "-framerate",str(fps),"-i",graph]
        else:
            st=self.probe(key,graph,True)
            log(str(st))
            if st["pix_fmt"]!="nv12" or abs(st["fps"]-hz*2)>.2:return "FAIL","unexpected NV12 format or rate"
            input_args=["-i",graph]
        sample=work/"motion.gray"
        rc,_=self.run(key,self.ff+input_args+["-vf","scale=96:54:flags=area,format=gray",
                                    "-fps_mode","passthrough","-f","rawvideo",sample])
        if rc:return "FAIL","raw decode"
        data=sample.read_bytes()
        count=len(data)//(96*54)
        log(f"input={hz*2} output={count}")
        if abs(count-hz*4)>3 or motion_check(data,hz,hz*2,log) is not True:
            return "FAIL",f"보간 미확인 {hz*2} → {count}"
        if "vce" not in self.ep:return "CHECK","움직임 확인 · VCE 없음"
        raw=work/"bf.y4m"
        rc,_=self.run(key,self.ff+input_args+["-frames:v","60","-pix_fmt","yuv420p",raw],45)
        if rc:return "FAIL","BFRC 프레임 전달 실패"
        try:
            ok=[]
            for dev in (0,1):
                for codec in ("hevc","h264"):
                    dst=work/f"{dev}{codec}.mkv"
                    rc,_=self.run(key,[self.ep["vce"],"--y4m","-i",raw,"--device",dev,"--codec",codec,
                                       "--preset","balanced","--cqp","25","-o",dst],45)
                    if rc or not dst.exists():continue
                    st=self.probe(key,dst,True)
                    if (abs(st["fps"]-hz*2)<.2 and int(st["nb_read_frames"])==60 and
                        (st["width"],st["height"],st["codec_name"],st["pix_fmt"])==(size*16//9,size,codec,"yuv420p")):
                        check=work/f"{dev}{codec}.gray"
                        rc,_=self.run(key,self.ff+["-xerror","-i",dst,"-vf","scale=480:270:flags=area,format=gray",
                                                   "-fps_mode","passthrough","-f","rawvideo",check])
                        log(f"device={dev} codec={codec} decoded marker check")
                        if not rc and check.stat().st_size==60*480*270 and marker_check(check.read_bytes(),hz,log,hz*2):
                            ok.append(f"{dev}/{codec}")
            return ("PASS","BFRC → VCE "+",".join(ok)) if ok else ("FAIL","보간 통과 · VCE 출력 실패")
        finally:raw.unlink(missing_ok=True)

    def bfrc_capture(self,key,work,size,hz,seconds):
        """Capped NV12 probe capture of a marker clip; returns (path,fps) or (None,note)."""
        from celscale_bfrc import explicit_graph
        from celscale_nv12 import validated_rate
        clip=work/"source.mp4"
        src=marker_source(size,hz).replace("duration=2",f"duration={seconds}")
        rc,_=self.run(key,self.ff+["-f","lavfi","-i",src,"-c:v","libx264",
                                   "-preset","veryfast","-pix_fmt","yuv420p",clip])
        if rc:return None,"패턴 생성 실패"
        dest=work/"probe";dest.mkdir()
        log=lambda msg:self.log(f"[{key}] {msg}")
        frames=int(hz*2*seconds)
        graph=explicit_graph(clip,dest,log,"nv12",timeout=90,max_frames=frames)
        if not graph:return None,"BFRC NV12 캡처 실패"
        samples=json.loads(graph.with_suffix(".json").read_text(encoding="utf8"))
        w=size*16//9
        fps=validated_rate(samples,w*size*3//2,graph.stat().st_size)
        log(f"NV12 probe {w}x{size} frames={len(samples)} fps={fps:.5f}")
        if abs(fps-hz*2)>.2:return None,f"BFRC {fps:.3f} fps (기대 {hz*2})"
        return graph,fps

    def bfrc_upscale_test(self,key):
        # The main-app shape end to end: BFRC interpolate 720p24->48,
        # upscale to 1080p, encode at a target size with one correction
        # pass (the same fit loop the main app runs), then verify the
        # decoded marker positions, fps, dimensions and final size.
        if "vce" not in self.ep:return "SKIP","VCEEncC 없음"
        work=self.tmp/key;work.mkdir()
        graph,fps=self.bfrc_capture(key,work,720,24,4)
        if not graph:return "FAIL",fps
        log=lambda msg:self.log(f"[{key}] {msg}")
        y4m=work/"up.y4m"
        rc,_=self.run(key,self.ff+["-f","rawvideo","-pixel_format","nv12",
            "-video_size","1280x720","-framerate",str(fps),"-i",graph,
            "-vf","scale=1920:1080:flags=lanczos","-pix_fmt","yuv420p",y4m],60)
        if rc:return "FAIL","업스케일 변환 실패"
        target=2*1024*1024;seconds=4
        kbps=int(target*8/seconds/1000)
        dst=None
        for attempt in (1,2):
            dst=work/f"out{attempt}.mkv"
            rc,_=self.run(key,[self.ep["vce"],"--y4m","-i",y4m,"--device","0",
                "--codec","hevc","--preset","balanced","--vbr",str(kbps),"-o",dst],90)
            if rc or not dst.exists():return "FAIL",f"VCE 인코딩 실패 rc={rc}"
            actual=dst.stat().st_size
            log(f"target attempt {attempt}: kbps={kbps} bytes={actual} ratio={actual/target:.3f}")
            if .8<=actual/target<=1.4:break
            kbps=max(100,int(kbps*target/max(actual,1)))
        else:
            return "FAIL",f"목표 용량 미달성 ratio={dst.stat().st_size/target:.3f}"
        st=self.probe(key,dst,True)
        if (st["width"],st["height"])!=(1920,1080) or abs(st["fps"]-48)>.2:
            return "FAIL",f"출력 규격 {st['width']}x{st['height']} {st['fps']:.3f}fps"
        check=work/"check.gray"
        rc,_=self.run(key,self.ff+["-xerror","-i",dst,"-vf",
            "scale=480:270:flags=area,format=gray","-fps_mode","passthrough",
            "-f","rawvideo",check],60)
        if rc or not marker_check(check.read_bytes(),24,log,48):
            return "FAIL","업스케일 후 마커 보간 검증 실패"
        return "PASS",f"BFRC 720p24→1080p48 VCE hevc {dst.stat().st_size}B (목표 {target}B)"

    def bfrc_stream_test(self,key):
        # Unbounded NV12 stream (main-app whole-film path): 10 s at 48 fps
        # is 480 frames, past the old 180-frame capture cap and 15 s graph
        # wait that made long sources impossible.
        from celscale_bfrc import stream_process,motion_check
        work=self.tmp/key;work.mkdir()
        clip=work/"source.mp4"
        src=marker_source(720,24).replace("duration=2","duration=10")
        rc,_=self.run(key,self.ff+["-f","lavfi","-i",src,"-c:v","libx264",
                                   "-preset","veryfast","-pix_fmt","yuv420p",clip])
        if rc:return "FAIL","패턴 생성 실패"
        log=lambda msg:self.log(f"[{key}] {msg}")
        gray=work/"stream.gray"
        child=stream_process(clip,work)
        ff=sp.Popen([str(self.ep["ff"]),"-nostdin","-y","-hide_banner",
            "-loglevel","warning","-f","rawvideo","-pixel_format","nv12",
            "-video_size","1280x720","-framerate","48","-i","-",
            "-vf","scale=96:54:flags=area,format=gray","-fps_mode","passthrough",
            "-f","rawvideo",str(gray)],stdin=child.stdout,
            stdout=sp.PIPE,stderr=sp.STDOUT,creationflags=HIDE)
        child.stdout.close()
        try:
            out,_=ff.communicate(timeout=180)
            child.wait(timeout=30)
        except sp.TimeoutExpired:
            child.kill();ff.kill()
            return "FAIL","스트림 타임아웃"
        report=work/"graph.log"
        if report.exists():log(report.read_text(encoding="utf8",errors="replace").strip())
        log("ffmpeg: "+out.decode("utf8","replace")[-500:])
        if child.returncode or ff.returncode:
            return "FAIL",f"스트림 종료 코드 child={child.returncode} ffmpeg={ff.returncode}"
        data=gray.read_bytes();count=len(data)//(96*54)
        log(f"stream frames={count}")
        if abs(count-480)>6:return "FAIL",f"스트림 프레임 {count} (기대 480)"
        if motion_check(data,24,48,log) is not True:
            return "FAIL","스트림 보간 움직임 검증 실패"
        return "PASS",f"BFRC NV12 스트림 480프레임 48fps"


    def test(self,key,case):
        title,mode,dev,codec,depth,size,frc,raw=case
        if mode=='graph':return self.graph_test(key,size)
        if mode=='bfrc_upscale':return self.bfrc_upscale_test(key)
        if mode=='bfrc_stream':return self.bfrc_stream_test(key)
        if mode in ('utf8','legacy'):return self.avs(key,mode)
        w,h=(size,size*16//9) if self.portrait else (size*16//9,size)
        dst=self.tmp/(key+('.'+codec if raw else '.mkv'))
        if mode in ('split','control'):
            src=self.tmp/(key+'.y4m')
            rc,_=self.run(key,self.ff+['-f','lavfi','-i',f'testsrc2=size={w}x{h}:rate=60','-frames:v','12','-pix_fmt','yuv420p',src])
            if rc:return 'FAIL','Y4M 생성 실패'
            if mode=='control':
                cmd=self.ff+['-i',src,'-c:v','libx264','-preset','ultrafast',dst]
            elif 'vce' not in self.ep:return 'SKIP','VCEEncC 없음'
            else:
                cmd=[self.ep['vce'],'--y4m','-i',src,'--device',dev,'--codec',codec,'--preset','balanced','--cqp','25','-o',dst]
        elif mode=='vce':
            if 'vce' not in self.ep:return 'SKIP','VCEEncC 없음'
            cmd=[self.ep['vce'],'--device',dev,'-i',self.clip,'--codec',codec,'--preset','balanced',
                 '--output-res',f'{w}x{h}','--vpp-resize','algo=lanczos3','--cqp','25']
            if depth==10:cmd+=['--output-depth','10']
            if frc:cmd+=['--vpp-frc']
            cmd+=['-o',dst]
        else:
            encoder='libx264' if mode=='cpu' else codec+'_amf'
            if encoder not in self.encoders:return 'SKIP',encoder+' 미지원'
            cmd=self.ff+['-i',self.clip,'-an','-vf',f'scale={w}:{h},format='+('p010le' if depth==10 else 'yuv420p'),
                         '-c:v',encoder,*(['-preset','ultrafast'] if mode=='cpu' else []),dst]
        try:rc,text=self.run(key,cmd,45)
        finally:
            if mode in ('split','control'):src.unlink(missing_ok=True)
        if rc or not dst.exists() or not dst.stat().st_size:
            cause=next((word for word in ['device operation failure','Unknown param','Unknown option','No device','failed to write header'] if word.lower() in text.lower()),'출력 실패')
            return 'FAIL',f'{cause} · rc={rc}'
        st=self.probe(key,dst,True)
        count=int(st.get('nb_read_frames') or 0)
        hz=st['fps']
        note=f"{st['codec_name']} {st['pix_fmt']} {st['width']}×{st['height']} {hz:.3f} fps {count}프레임"
        if (w,h,codec)!=(st['width'],st['height'],st['codec_name']) or (depth==10)!=('10' in st['pix_fmt']):
            return 'FAIL',note+' · 출력 규격 불일치'
        target=60 if frc or mode in ('split','control') else self.fps
        if (count!=12 if mode in ('split','control') else abs(count-self.count*target/self.fps)>3) or (not raw and abs(hz-target)>.2):
            return 'FAIL',note+' · 프레임 수/속도 불일치'
        rc,_=self.run(key,self.ff+['-xerror','-i',dst,'-an','-f','null','-'])
        if rc:return 'FAIL',note+' · 디코딩 오류'
        if frc:
            hashes=self.tmp/(key+'.md5')
            rc,_=self.run(key,self.ff+['-i',dst,'-an','-vf','scale=160:90,format=gray','-f','framemd5',hashes])
            if rc:return 'CHECK',note
            lines=[x.rsplit(',',1)[-1] for x in hashes.read_text().splitlines() if x and not x.startswith('#')]
            if sum(a!=b for a,b in zip(lines,lines[1:]))<=self.count:return 'CHECK',note+' · 중복 프레임 의심'
        return 'PASS',note
    def progress(self):
        self.post('progress',(len(self.rows),self.total,list(self.active.values())))
    def execute(self,job):
        i,case=job
        if self.cancel.is_set():return
        k=f'T{i:02d}'
        with self.lock:
            self.active[k]=k+' '+case[0]
            self.progress()
        t=time.monotonic()
        try:
            status,note=self.test(k,case)
        except Stop:status,note='STOP','사용자 중지'
        except Exception as e:
            status,note='FAIL',str(e)
            self.log(k+' '+traceback.format_exc())
        row=(k,case[0],status,round(time.monotonic()-t,2),self.clean(note))
        self.log(str(row))
        with self.lock:
            self.rows.append(row)
            self.active.pop(k)
            self.post('line',f'{k} {status}  {case[0]}  {row[-1]}')
            self.progress()
            with (self.root/'results.csv').open('a',encoding='utf8',newline='') as f:csv.writer(f).writerow(row)
    def main(self):
        result='완료'
        try:
            with (self.root/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
                csv.writer(f).writerow(['ID','시험','결과','소요 초','세부 정보'])
            with tempfile.TemporaryDirectory(prefix='CS_AMD_',ignore_cleanup_errors=True) as directory:
                self.tmp=Path(directory)
                self.prepare()
                jobs=self.cases();self.total=len(jobs)
                with futures.ThreadPoolExecutor(self.workers) as pool:
                    list(pool.map(self.execute,enumerate(jobs,1)))
                if self.cancel.is_set():result='중지'
        except Stop:result='중지'
        except Exception as e:
            self.log(traceback.format_exc())
            result='오류 · '+self.clean(str(e))
        # Keep separate winners for each requested size and interpolation mode.
        # Parallel timings are not used to rank devices.
        choices={}
        for k,title,state,elapsed,detail in sorted(self.rows):
            if state!="PASS":continue
            case=self.cases()[int(k[1:])-1]
            _,mode,dev,codec,depth,size,frc,raw=case
            if mode in ("graph","bfrc_upscale","bfrc_stream"):
                group=f'BFRC-{title}'
                if group not in choices:
                    choices[group]=((0,),dict(id=k,device=dev,encoder="bfrc",codec=codec,
                                        depth=depth,size=size,frc=True,raw=raw,verified=detail))
                continue
            if mode not in ("vce","amf","split"):continue
            group=f'{size}p-{"Y4M60" if mode=="split" else "FRC" if frc else "native"}'
            rank=(depth,codec=="hevc",not raw,0 if self.workers==2 else -elapsed)
            if group not in choices or rank>choices[group][0]:
                choices[group]=(rank,dict(id=k,device=dev,encoder=mode,codec=codec,depth=depth,
                                    size=size,frc=frc,raw=raw,verified=detail))
        profile={g:x[1] for g,x in choices.items()}
        for group,choice in profile.items():
            self.post("line",f"통과 조합 · {group} → {choice['id']} {choice['verified']}")
        (self.root/'verified.json').write_text(json.dumps(dict(input_fps=getattr(self,'fps',None),
            portrait=getattr(self,'portrait',None),status=result,profiles=profile),ensure_ascii=False,indent=2),encoding='utf8')
        counts={k:sum(r[2]==k for r in self.rows) for k in ['PASS','CHECK','FAIL','SKIP','STOP']}
        summary=result+' · '+' / '.join(f'{k} {v}' for k,v in counts.items())
        self.log(summary)
        with zipfile.ZipFile(self.report,'w',zipfile.ZIP_DEFLATED) as z:
            for name in ['diagnostic.log','results.csv','verified.json']:z.write(self.root/name,name)
        self.post('done',(summary,self.report))




def gui():
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    root=tk.Tk()
    root.title("CelScale · AMD 진단 1.9")
    root.geometry('850x650')
    root.minsize(680,540)
    root.configure(background='#101824')
    root.option_add('*Font',('Malgun Gothic',10))
    style=ttk.Style(root)
    style.theme_use('clam')
    style.configure('TProgressbar',background='#31c4ae',troughcolor='#26354b',borderwidth=0)
    style.configure('TButton',padding=(12,6),background='#33455c',foreground='white',borderwidth=0)
    style.map('TButton',background=[('active','#476585')],foreground=[('disabled','#96a6bb')])
    style.configure('Go.TButton',background='#007f70')
    style.configure('TCheckbutton',background='#101824',foreground='#d5e3f2')
    style.map('TCheckbutton',background=[('active','#101824')])
    panel=tk.Frame(root,bg='#101824')
    panel.pack(fill='both',expand=True,padx=22,pady=16)
    def label(txt,color='#ccdaeb',size=10):
        w=tk.Label(panel,text=txt,fg=color,bg='#101824',font=('Malgun Gothic',size),anchor='w',justify='left')
        w.pack(fill='x',pady=3)
        return w
    def row():
        f=tk.Frame(panel,bg='#101824')
        f.pack(fill='x',pady=5)
        return f
    label('CelScale   /   AMD 인코딩 진단','#f1f6fa',17)
    label('기존 엔진을 사용합니다. 영상이 없으면 가로 1080p 30fps 움직임 패턴을 자동 생성합니다.')
    src=tk.StringVar()
    f=row()
    entry=ttk.Entry(f,textvariable=src)
    entry.pack(side='left',fill='x',expand=True,ipady=5)
    def browse():
        name=filedialog.askopenfilename(title='시험할 영상 선택')
        if name:src.set(name)
    choose=ttk.Button(f,text='영상 선택',command=browse)
    choose.pack(side='left',padx=6)
    clear=ttk.Button(f,text='기본 패턴',command=lambda:src.set(''))
    clear.pack(side='left')
    f=row()
    tk.Label(f,text='시작 위치 (초)',fg='white',bg='#101824').pack(side='left')
    offset=ttk.Entry(f,width=8)
    offset.insert(0,'0')
    offset.pack(side='left',ipady=4,padx=8)
    par=tk.BooleanVar(value=False)
    parallel=ttk.Checkbutton(f,variable=par,text='2개 동시 시험  ·  GPU 경합으로 결과가 달라질 수 있습니다')
    parallel.pack(side='left',padx=6)
    status=label('준비됨   ·   2초 샘플로 45개 항목 검사','#57ded0',12)
    bar=ttk.Progressbar(panel,maximum=45)
    bar.pack(fill='x',pady=4)
    active=label('BFRC  /  VCEEncC  /  FFmpeg AMF  /  CPU')
    active.configure(height=2)
    body=row()
    body.pack_configure(expand=True,fill='both')
    console=tk.Text(body,bg='#192536',fg='#deecfc',wrap='word',font=('Malgun Gothic',10),height=8,
                    relief='flat',padx=10,pady=7,state='disabled')
    scroll=ttk.Scrollbar(body,command=console.yview)
    console.configure(yscrollcommand=scroll.set)
    scroll.pack(side='right',fill='y')
    console.pack(side='left',fill='both',expand=True)
    label('완료 후 결과 폴더의 ZIP 파일을 전달하세요. 영상은 포함되지 않으며 장치·경로 정보가 기록됩니다.','#a5bcd1',9)
    bus=queue.Queue()
    cancel=threading.Event()
    state={'busy':False,'folder':None,'closing':False}
    def post(kind,payload):bus.put((kind,payload))
    def line(text):
        console.configure(state='normal')
        console.insert('end',str(text)+chr(10))
        console.see('end')
        console.configure(state='disabled')
    def launch():
        if state['busy']:return
        source=Path(src.get().strip().strip('"')).resolve() if src.get().strip() else None
        if source and not source.is_file():
            messagebox.showerror('영상 확인','입력 파일을 찾을 수 없습니다.')
            return
        try:
            secs=float(offset.get()) if source else 0
            if not 0<=secs<1e7:raise ValueError
        except ValueError:
            messagebox.showerror('위치 확인','0 이상의 시작 시간을 초 단위로 입력하세요.')
            return
        cancel.clear()
        state.update(busy=True,folder=None)
        for btn in (start,entry,choose,clear,offset,parallel,folder):btn.configure(state='disabled')
        stop.configure(state='normal')
        status.configure(text='테스트 중   ·   엔진 검색 및 2초 샘플 준비')
        active.configure(text='기존 CelScale 엔진과 디스플레이 드라이버 확인 중')
        bar.configure(mode='indeterminate')
        bar.start(20)
        workers=par.get()
        def job():
            try:
                runner=Diagnostic(BASE,source,secs,workers,post,cancel)
                runner.main()
            except Exception as e:post('done',(f'진단 오류 · {e}',None))
        threading.Thread(target=job,daemon=True).start()
    def halt():
        cancel.set()
        status.configure(text='중지 중 · 로그 정리 중')
        stop.configure(state='disabled')
    def update():
        while not bus.empty():
            kind,v=bus.get()
            if kind=='line':line(v)
            if kind=='progress':
                done,total,names=v
                bar.stop()
                bar.configure(mode='determinate',maximum=total,value=done)
                if not cancel.is_set():
                    status.configure(text=f'테스트 중   ·   {done} / {total} 완료   ·   {len(names)}개 진행 중')
                active.configure(text=chr(10).join(names))
            if kind=='done':
                summary,path=v
                bar.stop()
                bar.configure(mode='determinate',value=0 if cancel.is_set() or summary.startswith('오류') else 45)
                status.configure(text=summary)
                active.configure(text='ZIP 저장 완료' if path else '결과 저장 실패')
                line(summary)
                if path:
                    line(path)
                    state['folder']=path.parent
                    folder.configure(state='normal')
                state['busy']=False
                stop.configure(state='disabled')
                for btn in (start,entry,choose,clear,offset,parallel):btn.configure(state='normal')
                if state['closing']:
                    root.destroy()
                    return
        root.after(120,update)
    def close():
        if state['busy']:
            state['closing']=True
            halt()
        else:root.destroy()
    f=row()
    start=ttk.Button(f,text='전체 진단 시작',command=launch,style='Go.TButton')
    start.pack(side='left')
    stop=ttk.Button(f,text='중지 및 로그 저장',state='disabled',command=halt)
    stop.pack(side='left',padx=8)
    folder=ttk.Button(f,text='결과 폴더 열기',state='disabled',command=lambda:os.startfile(state['folder']))
    folder.pack(side='right')
    root.protocol('WM_DELETE_WINDOW',close)
    root.after(120,update)
    root.mainloop()

if __name__=='__main__':
    if sys.argv[1:2] == ["--cs-build-graph"]:
        from celscale_bfrc import child
        sys.exit(child())
    if '--self-test' in sys.argv:
        Diagnostic(BASE,None,0,True,lambda *args:None,threading.Event()).main()
    else:gui()

