import base64, hashlib, json, os, re, subprocess, tempfile, time
from pathlib import Path
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor

manifest=Path(__file__).with_name("models.json")
if not manifest.exists():
    manifest=Path(__file__).resolve().parents[2]/"tela"/"models.json"
spec=json.loads(manifest.read_text())
root=Path(os.getenv("TELA_MODELS","/models"))
dit,turbo=[Path(p).name for p in spec["pins"] if p.startswith(("diffusion_models/","loras/"))]

parts_root=Path("/opt/h3")

def identity(path,digest):
    st=path.stat()
    return [digest,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]

def prepare_file(item):
    name,digest=item
    path=root/name
    marker=path.with_suffix(".verified.json")
    start=time.monotonic()
    try:
        if json.loads(marker.read_text())==identity(path,digest):
            return "cached"
    except (OSError,ValueError):
        pass
    parts=sorted((parts_root/name).parent.glob(path.name+".part*"))
    path.parent.mkdir(parents=True,exist_ok=True)
    if not parts and not path.exists():
        if not name.startswith(("diffusion_models/","loras/")) or spec["pins"].get(name)!=digest:
            raise RuntimeError("Bundled file missing: "+name)
        url="https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/"+spec["rev"]+"/"+name
        stream_model(url,path,digest)
    elif parts:
        tmp=path.with_suffix(".assembling")
        sha=hashlib.sha256()
        try:
            # One outstanding hash per model bounds memory and preserves byte order.
            with tmp.open("wb") as out, ThreadPoolExecutor(max_workers=1) as hashing:
                pending=None
                for i,part in enumerate(parts):
                    if part.name!=f"{path.name}.part{i:02d}":
                        raise ValueError("Non-contiguous parts: "+name)
                    with part.open("rb") as source:
                        while data:=source.read(8*1024*1024):
                            if pending:
                                pending.result()
                            pending=hashing.submit(sha.update,data)
                            out.write(data)
                if pending:
                    pending.result()
            if sha.hexdigest()!=digest:
                raise ValueError("Bundle digest mismatch: "+name)
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)
    else:
        with path.open("rb") as source:
            if hashlib.file_digest(source,"sha256").hexdigest()!=digest:
                raise ValueError("Bundle digest mismatch: "+name)
    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False) as f:
        json.dump(identity(path,digest),f)
    os.replace(f.name,marker)
    print("Verified model",name,round(time.monotonic()-start,2),"seconds")
    return "verified"

def prepare(ref=False,steps=8,quant="int8",diagnostic=False,eros=False,stage_checkpoint=None):
    # Keep application model discovery and HF download paths identical.
    root.mkdir(parents=True,exist_ok=True)
    os.environ["TELA_MODELS"]=str(root)
    os.environ["HF_HUB_OFFLINE"]="1"
    print("Powered by MiniMax H3 | shared encoder bundle")
    items=sorted(spec["pins"].items(),key=lambda x: not x[0].startswith(("text_encoders/","diffusion_models/")))
    extras={}
    for folder in ("diffusion_models","loras"):
        (root/folder).mkdir(exist_ok=True)
    if eros:
        items=[item for item in items if item[0].startswith(("text_encoders/","vae/"))]
    elif not ref:
        items=[item for item in items if not (
            (quant=="int4" and item[0].startswith("diffusion_models/")) or
            (steps==4 and not diagnostic and item[0].startswith("loras/")))]
    if ref:
        items=[item for item in items if not item[0].startswith("diffusion_models/")
               and (diagnostic or not item[0].startswith("loras/"))]
        print("Ref2VA only: skipping FL2VA checkpoint",flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        if stage_checkpoint:
            extras["metrics"]=pool.submit(stage_checkpoint)
        elif eros:
            extras["checkpoint"]=pool.submit(extra_path,"eros","diffusion_models")
        elif ref:
            extras["checkpoint"]=pool.submit(extra_path,quant,"diffusion_models")
            extras["turbo"]=pool.submit(extra_path,"ref"+str(steps),"loras")
        states=list(pool.map(prepare_file,items))
        resolved={key:future.result() for key,future in extras.items()}
    if "metrics" in resolved:
        resolved["checkpoint"]=resolved["metrics"].pop("checkpoint")
    print("Verified cache hits",states.count("cached"),"of",len(items))
    return states.count("cached"),resolved

def storage_host(url):
    u=urlparse(url)
    if (u.scheme!="https" or u.port not in (None,443) or u.username is not None
            or "\\" in u.netloc or u.fragment or not u.hostname):
        raise ValueError("Unapproved storage")
    return u.hostname

def fetch(url,path,limit,lora_id=None):
    import requests
    from lora_url_policy import lora_source, open_signed_lora
    host=storage_host(url)
    if lora_id is not None:
        if not re.fullmatch("[a-z0-9][a-z0-9_-]{0,63}",lora_id):
            raise ValueError("Invalid LoRA ID")
        provider=lora_source(url,lora_id)
        source=open_signed_lora(url,provider)
        label="LoRA "+provider
    else:
        if not host.endswith((".r2.cloudflarestorage.com",".amazonaws.com",".runpod.io")):
            raise ValueError("Unapproved frame storage")
        label="Frame"
    try:
        if lora_id is None:
            source=requests.get(url,stream=True,allow_redirects=False,timeout=(8,60))
        with source as r:
            if r.status_code!=200:
                raise ValueError(f"{label} HTTP {r.status_code}")
            with path.open("wb") as f:
                for chunk in r.iter_content(1048576):
                    if f.tell()+len(chunk)>limit:
                        raise ValueError(f"{label} exceeds registered size")
                    f.write(chunk)
                if lora_id is not None and f.tell()!=limit:
                    raise ValueError(f"{label} incomplete transfer")
    except requests.RequestException as exc:
        raise ValueError(f"{label} download {type(exc).__name__}") from None
    except OSError as exc:
        raise ValueError(f"{label} local write error {exc.errno}") from None

def command(x,tmp):
    action=x["action"]
    eros=x.get("model")=="erosmax"
    if eros and (action not in ("h3_t2v_generate","h3_generate","h3_first_last_generate") or x.get("steps",8)!=8
                 or x.get("quant","int8")!="int8" or x.get("adapter_check")):
        raise ValueError("ErosMax preview: INT8 8 steps only")
    ref=action=="h3_ref2va_generate"
    steps=x.get("steps",8)
    if not ref and action not in ("h3_t2v_generate","h3_generate","h3_first_last_generate"): raise ValueError("action")
    w,h,n,seed=(x[k] for k in ("width","height","length","seed"))
    hd=(w,h) in [(1280,736),(736,1280)] and n in ((73,124,192,243) if ref or eros else (76,124,196,244))
    if not all(type(v)==int for v in (w,h,n,seed)) or not (hd or (all(256<=v<=1024 and v%16==0 for v in (w,h)) and w*h<=786432)) or not 0<=seed<2**32 or n not in ((73,124,192,243,362) if ref or eros else (76,124,196,244,362)) or type(steps)!=int or steps not in (4,8) or x.get("quant","int8") not in ("int8","int4"): raise ValueError("settings")
    p=x["prompt"].strip()
    if not 0<len(p)<=(12000 if ref else 4000): raise ValueError("prompt")
    prompt=tmp/"prompt.txt"
    prompt.write_text(p)
    args=["tela","render","--checkpoint",dit,"--quant","dit=int8","--quant","text=int8","--quant","vae-video-dec=int8",
          "--lora",turbo+":1.0:branch","--sampler","euler","--cfg","1.0","--shift","6/3","--steps",str(steps),
          "--knots","1.0,0.947368,0.857143,0.666667,0.0" if steps==4 else "1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0",
          "--frames",str(n),"--size",f"{w}x{h}","--seed",str(seed),"--audio","generate","--prompt","@"+str(prompt),"-o",str(tmp/"clip.mp4")]
    if eros:
        # ErosMax has Turbo merged. Use the checkpoint's 12/3 schedule.
        args[args.index("--lora"):args.index("--frames")]=[
            "--sampler","res_multistep","--cfg","1.0","--shift","12/3","--steps","8","--spark","on"]
    if ref:
        refs=x.get("reference_images",[])
        if not 2<=len(refs)<=3: raise ValueError("references")
        mp=0.92 if x.get("ref_image_size")=="max" else w*h/1e6
        for i,item in enumerate(refs):
            target=tmp/f"ref{i}.png"
            if item.get("image_url"): fetch(item["image_url"],target,16000000)
            else:
                data=base64.b64decode(item["image"],validate=True)
                if not 0<len(data)<=16000000: raise ValueError("reference")
                target.write_bytes(data)
            args.extend(["--ref",f"{target}:{mp:.3f}mp"])
    elif action!="h3_t2v_generate":
        for key,flag in [("image","first"),("last_frame","last")]:
            if flag=="last" and action!="h3_first_last_generate": break
            target=tmp/(flag+".png")
            url=x.get(flag+"_frame_url")
            if url: fetch(url,target,16000000)
            else:
                data=base64.b64decode(x[key].split(",")[-1],validate=True)
                if len(data)>16000000: raise ValueError("frame")
                target.write_bytes(data)
            if eros and flag+"_frame_fit" in x:
                fit=x[flag+"_frame_fit"]
                if fit not in ("contain","cover"): raise ValueError("frame fit")
                vf=(f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2" if fit=="contain"
                    else f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}")
                fitted=tmp/(flag+"_fitted.png")
                media("-protocol_whitelist","file","-f","image2pipe","-i",target,"-frames:v",1,"-vf",vf+",setsar=1",fitted)
                target=fitted
            args.extend(["--"+flag+"-frame",str(target)])
    items=x.get("loras",[])
    if len(items)>5: raise ValueError("LoRA count")
    def adapter(entry):
        i,item=entry
        meta=item["registered"]
        s=float(item["strength"])
        size=meta["size"]
        limit=2 if eros else 1.5
        if not -limit<=s<=limit or not 0<size<=2147483648 or not re.fullmatch("[0-9a-f]{64}",meta["sha256"]): raise ValueError("LoRA metadata")
        target=tmp/f"adapter{i}.safetensors"
        fetch(meta["url"],target,size,meta["id"])
        with target.open("rb") as f:
            if target.stat().st_size!=size or hashlib.file_digest(f,"sha256").hexdigest()!=meta["sha256"]: raise ValueError("LoRA digest")
        method="fold" if eros else "branch"
        return f"{target}:{s}:{method}"
    if items:
        # Bound concurrent transfers and preserve fold order, including signed weights.
        with ThreadPoolExecutor(max_workers=2) as pool:
            for value in pool.map(adapter,enumerate(items)):
                args.extend(["--lora",value])
    return args

def benchmark_adapters(tmp,args):
    # Extract real disjoint layer groups only for an explicit diagnostic job.
    with (root/"loras"/turbo).open("rb") as f:
        length=int.from_bytes(f.read(8),"little")
        header=json.loads(f.read(length))
        for i in (0,1):
            tensors={}
            payload=bytearray()
            for key,info in header.items():
                if not key.startswith(f"diffusion_model.blocks.{i}.attn.out_proj."): continue
                a,b=info["data_offsets"]
                f.seek(8+length+a)
                pos=len(payload)
                payload.extend(f.read(b-a))
                tensors[key]={**info,"data_offsets":[pos,len(payload)]}
            if len(tensors)<2: raise RuntimeError("Missing test tensors")
            raw=json.dumps(tensors).encode()
            raw+=b" "*(-len(raw)%8)
            path=tmp/f"test{i}.safetensors"
            path.write_bytes(len(raw).to_bytes(8,"little")+raw+payload)
            args.extend(["--lora",f"{path}:0.1:branch"])

EXTRA={
    "eros":["https://huggingface.co/TenStrip/10Eros-Max/resolve/86b73ae46fe21a583d142b6d41d3889ad324d5ee/10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors",
            "776194990379ecaf81f8c56925164894f78f3ab27d905c23d85c1164f20ec5bc"],
    "fl4": [
        "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "c396a9a06f58399e9df9754b18299818d84a2ddd371724ba48fe4a41221437dc"
    ],
    "ref4": [
        "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "b4da466e43588004097dfbcde245ccc439c34a26bc997cb76a0b53a1d549ea0d"
    ],
    "ref8": [
        "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        "e56863a7524e0300729cbb7b64cc8b548d90698c1abbf7d83898b0122fbe1e81"
    ],
    "int4": [
        "https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/resolve/8d84e5ea06fcb341efb78478c2f5a947452f34d9/dit/minimax-h3-ref2va-int4.safetensors",
        "f058e417066074ff6d523c7ccfc839a5766b7721a78629d539b4881b71acff17"
    ],
    "int8": [
        "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779"
    ]
}

def stream_model(url,dest,digest):
    # Only called with pinned Hugging Face URLs. Never publish a partial file.
    tmp=dest.with_suffix(".partial")
    deadline=time.monotonic()+650
    try:
        for attempt in range(3):
            remaining=int(deadline-time.monotonic())
            if remaining<1: raise TimeoutError("Model download")
            sha=hashlib.sha256()
            with subprocess.Popen(["curl","--proto","=https","--proto-redir","=https",
                                   "--max-time",str(remaining),"-fsSL",url],
                                  stdout=subprocess.PIPE) as proc:
                try:
                    with tmp.open("wb") as out:
                        while chunk:=proc.stdout.read(4*1024*1024):
                            out.write(chunk)
                            sha.update(chunk)
                except BaseException:
                    proc.kill()
                    raise
                code=proc.wait()
            if not code: break
            if attempt==2: raise RuntimeError(f"Model download failed: curl {code}")
            time.sleep(2**attempt)
        if sha.hexdigest()!=digest: raise ValueError("Model digest")
        os.replace(tmp,dest)
    finally:
        tmp.unlink(missing_ok=True)

def extra_path(key,folder):
    started=time.monotonic()
    url,digest=EXTRA[key]
    dest=root/folder/url.split("/")[-1]
    if not dest.exists():
        stream_model(url,dest,digest)
    print("Ready",key,round(time.monotonic()-started,2),"seconds",flush=True)
    return dest.name

def int4_path():
    name="minimax-h3-fl2va-int4.safetensors"
    dest=root/"diffusion_models"/name
    if not dest.exists():
        url="https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/resolve/8d84e5ea06fcb341efb78478c2f5a947452f34d9/dit/"+name
        tmp=dest.with_suffix(".partial")
        try:
            subprocess.run(["curl","--proto","=https","-fsSL","--retry","2","-o",str(tmp),url],check=True,timeout=550)
            with tmp.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!="6ec95525090051baf6f2611c8ded5829141aea41534d50f51641f0c3ec36646c":
                    raise ValueError("INT4 digest")
            os.replace(tmp,dest)
        finally:
            tmp.unlink(missing_ok=True)
    return name

def finish_clip(tmp,x):
    path=tmp/"clip.mp4"
    hd=max(x["width"],x["height"])==1280
    if hd or path.stat().st_size>6400000:
        output=tmp/"output.mp4"
        crop=["-vf","crop=1280:720" if x["width"]==1280 else "crop=720:1280"] if hd else []
        # H3 pads the temporal grid. Trim both streams to the selected long HD duration.
        duration={196:"8",244:"10"}.get(x["length"]) if hd else None
        trim=["-t",duration] if duration else []
        rate=min(9000,int(46000/(x["length"]/24+1)))
        subprocess.run(["ffmpeg","-v","error","-i",str(path),*trim,*crop,"-c:v","libx264","-threads","4","-preset","fast","-crf","18","-maxrate",f"{rate}k","-bufsize",f"{rate}k","-pix_fmt","yuv420p","-c:a","aac","-b:a","128k","-movflags","+faststart",str(output)],check=True,timeout=150)
        output.replace(path)
    return path

def media(*args):
    subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-filter_complex_threads","2",*map(str,args)],check=True,timeout=160)

def extension_input(x,tmp):
    seconds=x["extend_seconds"]
    method=x.get("continuation","i2v")
    if x.get("model")=="erosmax" and method!="i2v": raise ValueError("ErosMax extension requires i2v")
    if type(seconds)!=int or seconds not in (3,5,8,10) or method not in ("i2v","ref2va"):
        raise ValueError("extension settings")
    src=tmp/"source.mp4"
    if x.get("video_url"):
        fetch(x["video_url"],src,20*1024**2)
    else:
        data=base64.b64decode(x["video"],validate=True)
        if len(data)>20*1024**2: raise ValueError("video size")
        src.write_bytes(data)
    streams=json.loads(subprocess.check_output(["ffprobe","-v","error","-protocol_whitelist","file","-f","mov","-show_streams","-of","json",str(src)],timeout=15))["streams"]
    v=next(s for s in streams if s["codec_type"]=="video")
    d=float(v["duration"])
    if not 0.5<=d<=60 or v["width"]*v["height"]>8294400: raise ValueError("MP4 duration 0.5–60s, up to 4K")
    w,h=x["width"],x["height"]
    if (w,h) in ((1280,736),(736,1280)):
        w,h=(1280,720) if w==1280 else (720,1280)
    elif not all(type(i)==int and 256<=i<=1024 and i%16==0 for i in (w,h)) or w*h>786432:
        raise ValueError("resolution")
    fit=f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1"
    frames=[]
    ref=method=="ref2va"
    for i,offset in enumerate(([0.4,0] if ref else [0])):
        file=tmp/f"tail{i}.png"
        media("-protocol_whitelist","file","-f","mov","-ss",max(0,d-offset-1),"-i",src,"-t",min(1,d-offset),"-vf",fit,"-an","-update",1,file)
        frames.append(base64.b64encode(file.read_bytes()).decode())
    y=dict(x,action="h3_ref2va_generate" if ref else "h3_generate",
           length=({3:73,5:124,8:192,10:243} if ref or x.get("model")=="erosmax" else {3:76,5:124,8:196,10:244})[seconds],
           image=frames[-1],reference_images=[{"image":f} for f in frames])
    if ref:
        y["prompt"]="Continue the same shot from <Picture 1> to <Picture 2>, starting at <Picture 2>. "+x["prompt"]
    return y,(src,d,any(s["codec_type"]=="audio" for s in streams),fit,seconds,ref)

def join_extension(path,src,d,audio,fit,seconds,ref):
    output=path.with_name("extended.mp4")
    rate=int(43000/(d+seconds))
    sound="[0:a:0]" if audio else "anullsrc=r=48000:cl=stereo,"
    skip=0 if ref else 1
    graph=(f"[0:v:0]{fit},fps=24,tpad=stop_mode=clone:stop_duration=0.1,trim=end_frame={round(d*24)},format=yuv420p,setpts=PTS-STARTPTS[v];"
           f"[1:v:0]{fit},fps=24,tpad=stop_mode=clone:stop_duration=0.1,trim=start_frame={skip}:end_frame={seconds*24+skip},format=yuv420p,setpts=PTS-STARTPTS[n];"
           "[v][n]concat=n=2:v=1:a=0[out];"
           f"{sound}aresample=48000,apad,atrim=duration={d},asetpts=PTS-STARTPTS[a];"
           f"[1:a:0]aresample=48000,apad,atrim=duration={seconds+0.04},asetpts=PTS-STARTPTS[b];"
           "[a][b]acrossfade=d=0.04[mix]")
    media("-protocol_whitelist","file","-f","mov","-i",src,"-i",path,"-filter_complex",graph,
          "-r",24,"-map","[out]","-map","[mix]","-c:v","libx264","-threads",4,"-preset","fast","-crf",18,
          "-maxrate",f"{rate}k","-bufsize",f"{rate}k","-c:a","aac","-b:a","128k","-movflags","+faststart",output)
    return output

def perf_fields(log):
    # Only expose numeric counters, never raw model logs or user prompts.
    lines=[line for line in log.splitlines() if "[tela:perf]" in line]
    if not lines:
        return {}
    line=lines[-1]
    fields={key+"_s":float(val) for key,val in
            re.findall(r"\b(load|enc|dit|vae)=([0-9]{1,5}\.[0-9]{1,4})s\b",line)}
    if "spark_fallback=dense" in line:
        fields["dense_fallback"]=True
    match=re.search(r"streamed_blocks=(\d{1,3})/(\d{1,3})",line)
    if match:
        fields["streamed_blocks"],fields["total_blocks"]=map(int,match.groups())
    return fields

def handler(job):
    with tempfile.TemporaryDirectory() as folder:
        tmp=Path(folder)
        x=job["input"]
        started=time.monotonic()
        join=None
        eros=x.get("model")=="erosmax"
        if x.get("action")=="h3_extend_generate":
            x,join=extension_input(x,tmp)
        args=command(x,tmp)
        start=time.monotonic()
        ref=x["action"]=="h3_ref2va_generate"
        steps=x.get("steps",8)
        diagnostic=x.get("adapter_check") is True and not x.get("loras")
        hits,models=prepare(ref,steps,x.get("quant","int8"),diagnostic,eros)
        if diagnostic:
            benchmark_adapters(tmp,args)
        if ref or steps==4:
            adapter=models["turbo"] if ref else extra_path("fl4","loras")
            args[args.index("--lora")+1]=adapter+":1.0:branch"
        if ref or eros:
            args[args.index(dit)]=models["checkpoint"]
        elif x.get("quant")=="int4":
            args[args.index(dit)]=int4_path()
        if x.get("quant")=="int4":
            args[args.index("dit=int8")]="dit=w4a8"
        ready=time.monotonic()
        # Capture both streams without buffering the entire renderer log in RAM.
        with tempfile.TemporaryFile() as log:
            r=subprocess.run(args,timeout=750,stdout=log,stderr=subprocess.STDOUT)
            rendered=time.monotonic()
            log.seek(max(0,log.tell()-65536))
            tail=log.read().decode("utf-8",errors="replace")
        if r.returncode:
            raise RuntimeError(f"Tela render exit {r.returncode}")
        timings=perf_fields(tail)
        timings.update(models.get("metrics",{}),prepare_s=ready-start,input_s=start-started,process_s=rendered-ready,steps=steps,
                       spark_requested="--spark" in args and args[args.index("--spark")+1]=="on")

        path=join_extension(tmp/"clip.mp4",*join) if join else finish_clip(tmp,x)
        if path.stat().st_size>7000000: raise ValueError("Preview clip too large")
        probe=subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=codec_type,width,height,nb_frames","-of","json",str(path)])
        encoded=base64.b64encode(path.read_bytes()).decode()
        timings["output_s"]=time.monotonic()-rendered
        print("Tela timings",json.dumps(dict(timings,prepare_s=ready-start)),flush=True)
        return {"tela_timings":timings,"outputs":[{"type":"video","filename":path.name,"data":encoded}],
                "streams":json.loads(probe)["streams"],"cached_models":hits,"load_s":ready-start,"render_s":time.monotonic()-ready}

if __name__=="__main__":
    import runpod
    runpod.serverless.start({"handler":handler})
