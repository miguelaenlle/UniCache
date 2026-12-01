#!/usr/bin/env python3
"""Materialize the historical engine plus current timing module; no venv copied."""
import argparse,hashlib,io,json,subprocess,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE='9edbf9b62fd803d27688c9f6218ccc555c32d169'
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'result/a100-offline-v3-engine')
    p.add_argument('--model-dir',type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();model=a.model_dir.resolve()
    if not (model/'config.json').is_file():p.error('--model-dir must contain config.json')
    if out.exists():p.error('--out already exists; do not overwrite a frozen experiment engine')
    out.mkdir(parents=True)
    data=subprocess.check_output(['git','archive',BASE],cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:archive.extractall(out,filter='data')
    timing=ROOT/'vllm/simulator/step_timing.py'
    (out/'vllm/simulator/step_timing.py').write_bytes(timing.read_bytes())
    dest=out/'models/Llama-3.2-3B-Instruct';dest.parent.mkdir(exist_ok=True);dest.symlink_to(model,target_is_directory=True)
    (out/'engine-provenance.json').write_text(json.dumps(dict(base_commit=BASE,
        timing_sha256=hashlib.sha256(timing.read_bytes()).hexdigest(),model_dir=str(model)),indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
