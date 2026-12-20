import base64, hashlib, json, os, re, subprocess, tempfile, time
from pathlib import Path
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor

spec=json.loads(Path(__file__).with_name("models.json").read_text())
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
        raise RuntimeError("Bundled file missing: "+name)
    if parts:
        tmp=path.with_suffix(".assembling")
        sha=hashlib.sha256()
        try:
            with tmp.open("wb") as out:
                for i,part in enumerate(parts):
                    if part.name!=f"{path.name}.part{i:02d}":
                        raise ValueError("Non-contiguous parts: "+name)
                    with part.open("rb") as source:
                        while data:=source.read(8*1024*1024):
                            sha.update(data)
                            out.write(data)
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
    print("Verified bundled",name,round(time.monotonic()-start,2),"seconds")
    return "verified"

def prepare():
    # Keep application model discovery and HF download paths identical.
    root.mkdir(parents=True,exist_ok=True)
    os.environ["TELA_MODELS"]=str(root)
    os.environ["HF_HUB_OFFLINE"]="1"
    print("Powered by MiniMax H3 | offline bundle")
    items=sorted(spec["pins"].items(),key=lambda x: not x[0].startswith(("text_encoders/","diffusion_models/")))
    with ThreadPoolExecutor(max_workers=2) as pool:
        states=list(pool.map(prepare_file,items))
    print("Verified cache hits",states.count("cached"),"of",len(items))
    return states.count("cached")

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
    if action not in ("h3_t2v_generate","h3_generate","h3_first_last_generate"): raise ValueError("action")
    w,h,n,seed=(x[k] for k in ("width","height","length","seed"))
    if not all(type(v)==int for v in (w,h,n,seed)) or not all(256<=v<=1024 and v%16==0 for v in (w,h)) or w*h>786432 or not 0<=seed<2**32 or n not in (76,124) or x.get("steps",8)!=8: raise ValueError("settings")
    p=x["prompt"].strip()
    if not 0<len(p)<=4000: raise ValueError("prompt")
    prompt=tmp/"prompt.txt"
    prompt.write_text(p)
    args=["tela","render","--checkpoint",dit,"--quant","dit=int8","--quant","text=int8","--quant","vae-video-dec=int8",
          "--lora",turbo+":1.0:fold","--sampler","euler","--cfg","1.0","--shift","6/3","--steps","8",
          "--knots","1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0",
          "--frames",str(n),"--size",f"{w}x{h}","--seed",str(seed),"--audio","generate","--prompt","@"+str(prompt),"-o",str(tmp/"clip.mp4")]
    if action!="h3_t2v_generate":
        for key,flag in [("image","first"),("last_frame","last")]:
            if flag=="last" and action!="h3_first_last_generate": break
            target=tmp/(flag+".png")
            url=x.get(flag+"_frame_url")
            if url: fetch(url,target,16000000)
            else:
                data=base64.b64decode(x[key].split(",")[-1],validate=True)
                if len(data)>16000000: raise ValueError("frame")
                target.write_bytes(data)
            args.extend(["--"+flag+"-frame",str(target)])
    items=x.get("loras",[])
    if len(items)>5: raise ValueError("LoRA count")
    for i,item in enumerate(items):
        meta=item["registered"]
        s=float(item["strength"])
        size=meta["size"]
        if not -1.5<=s<=1.5 or not 0<size<=2147483648 or not re.fullmatch("[0-9a-f]{64}",meta["sha256"]): raise ValueError("LoRA metadata")
        target=tmp/f"adapter{i}.safetensors"
        fetch(meta["url"],target,size,meta["id"])
        with target.open("rb") as f:
            if target.stat().st_size!=size or hashlib.file_digest(f,"sha256").hexdigest()!=meta["sha256"]: raise ValueError("LoRA digest")
        args.extend(["--lora",f"{target}:{s}:branch"])
    return args

def handler(job):
    with tempfile.TemporaryDirectory() as folder:
        tmp=Path(folder)
        args=command(job["input"],tmp)
        start=time.monotonic()
        hits=prepare()
        ready=time.monotonic()
        r=subprocess.run(args,timeout=750)
        if r.returncode: raise RuntimeError(f"Tela render exit {r.returncode}")
        path=tmp/"clip.mp4"
        if path.stat().st_size>7000000: raise ValueError("Preview clip too large")
        probe=subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=codec_type,width,height,nb_frames","-of","json",str(path)])
        return {"outputs":[{"type":"video","filename":path.name,"data":base64.b64encode(path.read_bytes()).decode()}],
                "streams":json.loads(probe)["streams"],"cached_models":hits,"load_s":ready-start,"render_s":time.monotonic()-ready}

if __name__=="__main__":
    import runpod
    runpod.serverless.start({"handler":handler})
