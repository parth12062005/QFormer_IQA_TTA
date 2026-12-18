#!/usr/bin/env python3
"""
Temporary Single-Session Colab Orchestrator (`g4-synth`) for Figure-2 SFT Description Synthesis:
- Provisions `g4-synth` (G4 -> A100 -> L4 fallback) without touching active VLM sessions (`g4-pixtral`, `g4-pixtral2`, `g4-llama32`).
- Uploads `synartifact_raw_manifest.csv` (1,310 rows) + `hadm_raw_manifest.csv` (37,554 rows) (~2 MB compressed).
- Runs `Qwen/Qwen2.5-14B-Instruct` (or 7B fallback) at `bs=384..640` to synthesize Figure-2 localized quality descriptions.
- Downloads completed `synartifact_fig2_sft.csv` and `hadm_fig2_sft.csv` and UNCONDITIONALLY shuts down `g4-synth` on exit.
"""

import os
import sys
import gzip
import base64
import time
import subprocess

COLAB_BIN = "/home/ovais/.local/bin/colab"
SESSION = "g4-synth"
HF_TOKEN_FILE = "/home/ovais/.cache/huggingface/token"
LOCAL_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/mllm_sft_descriptions"
WORKER_LOCAL = "/home/ovais/QFormer_IQA_TTA/scratch/remote_fig2_llm_worker.py"

SYN_IN = os.path.join(LOCAL_DIR, "synartifact_raw_manifest.csv")
HADM_IN = os.path.join(LOCAL_DIR, "hadm_raw_manifest.csv")
SYN_OUT = os.path.join(LOCAL_DIR, "synartifact_fig2_sft.csv")
HADM_OUT = os.path.join(LOCAL_DIR, "hadm_fig2_sft.csv")


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] [Fig2-Synth] {msg}", flush=True)


def run_cmd(cmd: list, timeout: int = 120, input_text: str = None) -> subprocess.CompletedProcess:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(input=input_text, timeout=timeout)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    except subprocess.TimeoutExpired:
        proc.kill()
        return subprocess.CompletedProcess(cmd, 124, "", f"Timeout after {timeout}s")


def colab_exec(py_code: str, timeout: int = 75) -> subprocess.CompletedProcess:
    inner = max(15, timeout - 10)
    return run_cmd([COLAB_BIN, "exec", "-s", SESSION, "--timeout", str(inner)], timeout=timeout, input_text=py_code)


def upload_file(local_path: str, remote_path: str):
    with open(local_path, "rb") as f:
        raw = f.read()
    gz = gzip.compress(raw, compresslevel=6)
    b64 = base64.b64encode(gz).decode("ascii")
    chunks = [b64[i : i + 900_000] for i in range(0, len(b64), 900_000)] or [""]
    tmp_gz = remote_path + ".up.gz"
    for i, ch in enumerate(chunks):
        mode = "wb" if i == 0 else "ab"
        py = f"import base64\nwith open({repr(tmp_gz)}, {repr(mode)}) as f: f.write(base64.b64decode({repr(ch)}))\nprint('OK')\n"
        for att in range(4):
            r = colab_exec(py, timeout=75)
            if r.returncode == 0 and "OK" in (r.stdout or ""):
                break
            time.sleep(2)
        else:
            raise RuntimeError(f"Upload failed on chunk {i} of {local_path}")
    fin = (
        "import gzip, os\n"
        f"with gzip.open({repr(tmp_gz)}, 'rb') as a, open({repr(remote_path)}, 'wb') as b: b.write(a.read())\n"
        f"os.remove({repr(tmp_gz)})\n"
        f"print('SIZE=' + str(os.path.getsize({repr(remote_path)})))\n"
    )
    r = colab_exec(fin, timeout=75)
    if f"SIZE={len(raw)}" not in (r.stdout or ""):
        raise RuntimeError(f"Size mismatch uploading {local_path}: {r.stdout} {r.stderr}")
    log(f"Uploaded {os.path.basename(local_path)} ({len(raw)/1024:.1f} KB -> {len(gz)/1024:.1f} KB gz)")


def download_file(remote_path: str, local_path: str) -> bool:
    remote_gz = remote_path + ".dl.gz"
    prep = (
        "import os, gzip, shutil\n"
        f"if not os.path.exists({repr(remote_path)}):\n"
        "    print('MISSING')\n"
        "else:\n"
        f"    with open({repr(remote_path)}, 'rb') as a, gzip.open({repr(remote_gz)}, 'wb', compresslevel=6) as b:\n"
        "        shutil.copyfileobj(a, b)\n"
        f"    print('GZ=' + str(os.path.getsize({repr(remote_gz)})))\n"
    )
    r = colab_exec(prep, timeout=75)
    out = r.stdout or ""
    if "MISSING" in out or "GZ=" not in out:
        return False
    gz_sz = int(out.split("GZ=")[1].splitlines()[0].strip())
    buf = bytearray()
    off = 0
    while off < gz_sz:
        py = (
            "import base64\n"
            f"with open({repr(remote_gz)}, 'rb') as f:\n"
            f"    f.seek({off})\n"
            "    d = f.read(700000)\n"
            "print('B64=' + base64.b64encode(d).decode('ascii'))\n"
        )
        r2 = colab_exec(py, timeout=75)
        o2 = r2.stdout or ""
        if "B64=" not in o2:
            return False
        chunk = base64.b64decode(o2.split("B64=")[1].splitlines()[0].strip())
        if not chunk:
            break
        buf.extend(chunk)
        off += len(chunk)
    colab_exec(f"import os\nif os.path.exists({repr(remote_gz)}): os.remove({repr(remote_gz)})\n", timeout=30)
    raw = gzip.decompress(bytes(buf))
    tmp_l = local_path + ".tmp"
    with open(tmp_l, "wb") as f:
        f.write(raw)
    os.replace(tmp_l, local_path)
    return True


def provision_synth_session() -> bool:
    chk = run_cmd([COLAB_BIN, "sessions"], timeout=90)
    if SESSION in (chk.stdout + chk.stderr):
        log(f"Reusing existing {SESSION} session.")
        return True
    for gpu in ("G4", "A100", "L4", "T4"):
        log(f"Requesting temporary Colab {gpu} session `{SESSION}`...")
        res = run_cmd([COLAB_BIN, "new", "-s", SESSION, "--gpu", gpu], timeout=240)
        out = (res.stdout + "\n" + res.stderr).strip()
        if res.returncode == 0:
            log(f"Allocated {gpu} for `{SESSION}`!")
            return True
        log(f"Could not allocate {gpu}: {out}")
    return False


def stop_synth_session():
    log(f"Shutting down temporary session `{SESSION}` immediately...")
    r = run_cmd([COLAB_BIN, "stop", "-s", SESSION], timeout=120)
    log(f"Stopped `{SESSION}`: {(r.stdout + r.stderr).strip()}")


def main():
    if not provision_synth_session():
        log("ERROR: Could not allocate a 4th Colab session right now.")
        sys.exit(2)

    try:
        colab_exec("import os; os.makedirs('/content/fig2_synth', exist_ok=True); print('DIR_OK')", timeout=60)
        upload_file(WORKER_LOCAL, "/content/fig2_synth/remote_fig2_llm_worker.py")
        upload_file(SYN_IN, "/content/fig2_synth/synartifact_raw_manifest.csv")
        upload_file(HADM_IN, "/content/fig2_synth/hadm_raw_manifest.csv")
        if os.path.exists(SYN_OUT):
            upload_file(SYN_OUT, "/content/fig2_synth/synartifact_fig2_sft.csv")
        if os.path.exists(HADM_OUT):
            upload_file(HADM_OUT, "/content/fig2_synth/hadm_fig2_sft.csv")

        hf_token = open(HF_TOKEN_FILE).read().strip() if os.path.exists(HF_TOKEN_FILE) else ""
        launch_py = f"""
import os, subprocess
env = os.environ.copy()
env["HF_TOKEN"] = {repr(hf_token)}
env["PYTHONUNBUFFERED"] = "1"
cmd = [
    "python3", "-u", "/content/fig2_synth/remote_fig2_llm_worker.py",
    "--in_csvs", "/content/fig2_synth/synartifact_raw_manifest.csv", "/content/fig2_synth/hadm_raw_manifest.csv",
    "--out_csvs", "/content/fig2_synth/synartifact_fig2_sft.csv", "/content/fig2_synth/hadm_fig2_sft.csv",
    "--batch_size", "384",
    "--max_new_tokens", "88",
]
logf = open("/content/fig2_synth/worker.log", "w")
p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
with open("/content/fig2_synth/worker.pid", "w") as pf:
    pf.write(str(p.pid))
print("LAUNCHED_PID=" + str(p.pid))
"""
        r = colab_exec(launch_py, timeout=60)
        log("Remote worker launch: " + (r.stdout + r.stderr).strip())

        log_offset = 0
        last_sync = time.time()
        while True:
            time.sleep(15)
            poll_py = f"""
import os
pid = int(open('/content/fig2_synth/worker.pid').read().strip())
alive = os.path.exists(f'/proc/{{pid}}')
data = ''
sz = 0
if os.path.exists('/content/fig2_synth/worker.log'):
    with open('/content/fig2_synth/worker.log', 'r', errors='ignore') as f:
        f.seek({log_offset})
        data = f.read(60000)
        sz = f.tell()
print(f'ALIVE={{alive}} POS={{sz}}')
print('---LOG---')
print(data, end='')
"""
            pr = colab_exec(poll_py, timeout=60)
            out = pr.stdout or ""
            if "ALIVE=" in out and "---LOG---" in out:
                hdr, body = out.split("---LOG---\n", 1) if "---LOG---\n" in out else out.split("---LOG---", 1)
                alive = "ALIVE=True" in hdr
                for tok in hdr.split():
                    if tok.startswith("POS="):
                        log_offset = int(tok.split("=")[1])
                for ln in body.replace("\r", "\n").splitlines():
                    if ln.strip():
                        print(f"  [g4-synth] {ln.strip()}", flush=True)
                if time.time() - last_sync >= 60:
                    download_file("/content/fig2_synth/synartifact_fig2_sft.csv", SYN_OUT)
                    download_file("/content/fig2_synth/hadm_fig2_sft.csv", HADM_OUT)
                    last_sync = time.time()
                if not alive:
                    log("Remote synthesis worker finished! Downloading final CSVs...")
                    break

        ok_syn = download_file("/content/fig2_synth/synartifact_fig2_sft.csv", SYN_OUT)
        ok_hadm = download_file("/content/fig2_synth/hadm_fig2_sft.csv", HADM_OUT)
        log(f"Final download status: synartifact={ok_syn}, hadm={ok_hadm}")
        if not (ok_syn and ok_hadm):
            sys.exit(1)
    finally:
        stop_synth_session()


if __name__ == "__main__":
    main()
