import gzip, hashlib, io, json, os, tarfile, subprocess, tempfile
from pathlib import Path
from urllib.parse import urljoin, urlsplit

REPO = 'towtsubac-dev/tela-h3'
URL = f'https://ghcr.io/v2/{REPO}/'
SOURCE = 'sha256:bdd7ceddd8f5e819b3413a276d45f9bb3653409845d70084d6e5402bddada54c'

def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()

def main():
    import requests
    auth = requests.get("https://ghcr.io/token", params={
        "service": "ghcr.io", "scope": f"repository:{REPO}:pull,push"
    }, auth=(os.environ['GITHUB_ACTOR'], os.environ['GH_TOKEN']), timeout=30)
    auth.raise_for_status()
    headers = {"Authorization": "Bearer " + auth.json()["token"],
               "Accept": "application/vnd.oci.image.manifest.v1+json"}

    def fetch(kind, sha):
        r = requests.get(URL + kind + '/' + sha, headers=headers, timeout=30)
        r.raise_for_status()
        assert digest(r.content) == sha
        return r.content

    def upload(blob):
        sha = digest(blob)
        r = requests.post(URL + 'blobs/uploads/', headers=headers, timeout=30)
        r.raise_for_status()
        location = urljoin(URL, r.headers['Location'])
        assert urlsplit(location).netloc == 'ghcr.io' and location.startswith(URL)
        r = requests.put(location, params={'digest': sha}, data=blob, timeout=30,
                         headers={**headers, 'Content-Type': 'application/octet-stream'})
        r.raise_for_status()
        assert fetch('blobs', sha) == blob
        return dict(digest=sha, size=len(blob))

    manifest = json.loads(fetch('manifests', SOURCE))
    config = json.loads(fetch('blobs', manifest['config']['digest']))

    layers = manifest["layers"]
    print('Layers (MB)', [round(x['size']/1e6,2) for x in layers],flush=True)
    files = {}
    for layer in reversed(layers):
        if layer["size"] > 400_000_000:
            continue
        with tarfile.open(fileobj=io.BytesIO(fetch('blobs',layer['digest'])),mode='r|*') as archive:
            for m in archive:
                if m.isfile() and m.name.endswith(TARGETS) and m.size < 1_000_000:
                    files.setdefault(m.name, archive.extractfile(m).read())
        if all(any(k.endswith(t) for k in files) for t in TARGETS):
            break
    print('Files', list(files),flush=True)
    assert len(files)==len(TARGETS)
    patch(files)
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as archive:
        for name, content in files.items():
            compile(content,name,'exec')
            item=tarfile.TarInfo(name)
            item.size=len(content)
            item.mode=0o755
            archive.addfile(item,io.BytesIO(content))
    raw=buf.getvalue()
    layers.append(dict(upload(gzip.compress(raw,mtime=0)),mediaType=layers[-1]['mediaType']))
    config['rootfs']['diff_ids'].append(digest(raw))
    config['history'].append({'created_by':'PRISM H264 CRF 16'})
    manifest['config'].update(upload(json.dumps(config, separators=(',', ':')).encode()))
    body = json.dumps(manifest, separators=(',', ':')).encode()
    tag = 'prism-crf16-' + os.environ['GITHUB_SHA']
    r = requests.put(URL + 'manifests/' + tag, data=body, timeout=30,
                     headers={**headers, 'Content-Type': manifest['mediaType']})
    r.raise_for_status()
    assert fetch('manifests', digest(body)) == body

    print('PUBLISHED',digest(body))

TARGETS=('/prism.py','/worker.py')
def patch(files):
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/'bundle/offline'
        d.mkdir(parents=True)
        for name, data in files.items():
            (d/Path(name).name).write_bytes(data)
        subprocess.run(['git','apply','--no-index',str(Path('prism-quality.patch').resolve())],cwd=tmp,check=True)
        for name in files:
            files[name]=(d/Path(name).name).read_bytes()

main()
