#!/usr/bin/env python3
"""
Resilient Parallel Colab Orchestrator (`llama-ft-4desc`) for 4-Aspect (`raw_4desc`) Dual-Branch Fine-Tuning
of `meta-llama/Llama-3.2-11B-Vision-Instruct` on `SynArtifact + HADM` (Zero EvalMI; LoRA r=4, alpha=32, bs=1, lr=1e-5, 40,000 steps).

Capabilities:
1. Waits cleanly for `synartifact_4desc_sft.csv` (1,310 rows) and `hadm_4desc_sft.csv` (37,554 rows) to finish merging
   locally BEFORE provisioning Colab GPU so zero Colab compute sits idle waiting for CSV synthesis.
2. Provisions isolated Colab GPU session `llama-ft-4desc` (`G4` -> `A100`) running in parallel alongside `llama-ft`.
3. Syncs `best` and `latest` adapters + ScoreMLP every 2,000 steps to
   `/home/ovais/QFormer_IQA_TTA/checkpoints/mllm_finetune_acm26/llama32_11b_4desc/`.
4. Unconditionally executes `colab stop -s llama-ft-4desc` (`0.00/hr`) in `finally:` upon completion or exit.
"""

import os
import sys
import csv
import gzip
import time
import base64
import tarfile
import subprocess

COLAB_BIN = "/home/ovais/.local/bin/colab"
SESSION = "llama-ft-4desc"
HF_TOKEN_FILE = "/home/ovais/.cache/huggingface/token"

WORKER_LOCAL = "/home/ovais/QFormer_IQA_TTA/scratch/remote_acm26_llama32_finetune.py"
SYN_4DESC_CSV = "/home/ovais/QFormer_IQA_TTA/dataset/mllm_sft_descriptions/synartifact_4desc_sft.csv"
HADM_4DESC_CSV = "/home/ovais/QFormer_IQA_TTA/dataset/mllm_sft_descriptions/hadm_4desc_sft.csv"

LOCAL_CKPT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/mllm_finetune_acm26/llama32_11b_4desc"
os.makedirs(LOCAL_CKPT_DIR, exist_ok=True)


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [LLaMA-4DESC-FT] {msg}", flush=True)


def wait_for_4desc_csvs_ready():
    csv.field_size_limit(10_000_000)
    while True:
        syn_n = 0
        hadm_n = 0
        if os.path.exists(SYN_4DESC_CSV):
            try:
                with open(SYN_4DESC_CSV, "r", encoding="utf-8") as f:
                    syn_n = sum(1 for _ in csv.DictReader(f))
            except Exception:
                syn_n = 0
        if os.path.exists(HADM_4DESC_CSV):
            try:
                with open(HADM_4DESC_CSV, "r", encoding="utf-8") as f:
                    hadm_n = sum(1 for _ in csv.DictReader(f))
            except Exception:
                hadm_n = 0
        if syn_n >= 1310 and hadm_n >= 37554:
            log(f"Verified 4-aspect SFT manifests ready: synartifact={syn_n}/1310, hadm={hadm_n}/37554!")
            return
        log(f"Waiting for 4-aspect CSV synthesis completion before claiming Colab GPU (syn={syn_n}/1310, hadm={hadm_n}/37554)...")
        time.sleep(20)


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


def colab_exec(py_code: str, timeout: int = 90) -> subprocess.CompletedProcess:
    inner = max(15, timeout - 10)
    return run_cmd([COLAB_BIN, "exec", "-s", SESSION, "--timeout", str(inner)], timeout=timeout, input_text=py_code)


def upload_file(local_path: str, remote_path: str, compress: bool = True):
    with open(local_path, "rb") as f:
        raw = f.read()
    payload = gzip.compress(raw, compresslevel=6) if compress else raw
    b64 = base64.b64encode(payload).decode("ascii")
    chunks = [b64[i : i + 900_000] for i in range(0, len(b64), 900_000)] or [""]
    tmp_p = remote_path + (".up.gz" if compress else ".up")
    for i, ch in enumerate(chunks):
        mode = "wb" if i == 0 else "ab"
        py = f"import base64\nwith open({repr(tmp_p)}, {repr(mode)}) as f: f.write(base64.b64decode({repr(ch)}))\nprint('OK')\n"
        for att in range(5):
            r = colab_exec(py, timeout=85)
            if r.returncode == 0 and "OK" in (r.stdout or ""):
                break
            time.sleep(2 * (att + 1))
        else:
            raise RuntimeError(f"Upload failed on chunk {i} of {local_path}")
    if compress:
        fin = (
            "import gzip, os\n"
            f"with gzip.open({repr(tmp_p)}, 'rb') as a, open({repr(remote_path)}, 'wb') as b: b.write(a.read())\n"
            f"os.remove({repr(tmp_p)})\n"
            f"print('SIZE=' + str(os.path.getsize({repr(remote_path)})))\n"
        )
    else:
        fin = (
            "import os\n"
            f"os.replace({repr(tmp_p)}, {repr(remote_path)})\n"
            f"print('SIZE=' + str(os.path.getsize({repr(remote_path)})))\n"
        )
    r = colab_exec(fin, timeout=85)
    if f"SIZE={len(raw)}" not in (r.stdout or ""):
        raise RuntimeError(f"Size mismatch uploading {local_path}: {r.stdout} {r.stderr}")
    log(f"Uploaded {os.path.basename(local_path)} ({len(raw)/(1024*1024):.2f} MB -> {len(payload)/(1024*1024):.2f} MB xfer)")


def download_binary_file(remote_path: str, local_path: str) -> bool:
    sz_r = colab_exec(
        f"import os\nprint('SZ=' + str(os.path.getsize({repr(remote_path)}) if os.path.exists({repr(remote_path)}) else -1))\n",
        timeout=45,
    )
    out = sz_r.stdout or ""
    if "SZ=" not in out:
        return False
    sz = int(out.split("SZ=")[1].splitlines()[0].strip())
    if sz <= 0:
        return False
    buf = bytearray()
    off = 0
    while off < sz:
        py = (
            "import base64\n"
            f"with open({repr(remote_path)}, 'rb') as f:\n"
            f"    f.seek({off})\n"
            "    d = f.read(850000)\n"
            "print('B64=' + base64.b64encode(d).decode('ascii'))\n"
        )
        for att in range(4):
            r2 = colab_exec(py, timeout=85)
            o2 = r2.stdout or ""
            if "B64=" in o2:
                chunk = base64.b64decode(o2.split("B64=")[1].splitlines()[0].strip())
                break
            time.sleep(2 * (att + 1))
        else:
            return False
        if not chunk:
            break
        buf.extend(chunk)
        off += len(chunk)
    tmp_l = local_path + ".tmp"
    with open(tmp_l, "wb") as f:
        f.write(bytes(buf))
    os.replace(tmp_l, local_path)
    return True


def sync_remote_checkpoints_to_local() -> bool:
    pack_py = """
import os, tarfile
ckpt_root = '/content/acm26_llama32_4desc/checkpoints'
tar_p = '/content/acm26_llama32_4desc/ckpt_sync.tar.gz'
if not os.path.isdir(ckpt_root):
    print('NO_CKPT')
else:
    with tarfile.open(tar_p, 'w:gz', compresslevel=5) as tf:
        for name in ('best', 'latest', 'latest_step.txt'):
            p = os.path.join(ckpt_root, name)
            if os.path.exists(p):
                tf.add(p, arcname=name)
    print('TAR_OK=' + str(os.path.getsize(tar_p)))
"""
    r = colab_exec(pack_py, timeout=120)
    if "TAR_OK=" not in (r.stdout or ""):
        return False
    local_tar = os.path.join(LOCAL_CKPT_DIR, "ckpt_sync.tar.gz")
    ok = download_binary_file("/content/acm26_llama32_4desc/ckpt_sync.tar.gz", local_tar)
    colab_exec(
        "import os\nif os.path.exists('/content/acm26_llama32_4desc/ckpt_sync.tar.gz'): os.remove('/content/acm26_llama32_4desc/ckpt_sync.tar.gz')\n",
        timeout=35,
    )
    if ok and os.path.exists(local_tar):
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(LOCAL_CKPT_DIR)
        log(f"Synced remote 4-desc checkpoints -> {LOCAL_CKPT_DIR} ({os.path.getsize(local_tar)/(1024*1024):.1f} MB)")
        return True
    return False


def session_is_listed(text: str) -> bool:
    import re
    return bool(re.search(rf"(?<![\w-]){re.escape(SESSION)}(?![\w-])", text or ""))


def wait_and_provision_colab_gpu() -> bool:
    chk = run_cmd([COLAB_BIN, "sessions"], timeout=90)
    if session_is_listed(chk.stdout + chk.stderr):
        log(f"Reusing existing `{SESSION}` Colab session.")
        return True

    wait_round = 0
    while True:
        for gpu in ("G4", "A100"):
            res = run_cmd([COLAB_BIN, "new", "-s", SESSION, "--gpu", gpu], timeout=240)
            out = (res.stdout + "\n" + res.stderr).strip()
            if res.returncode == 0:
                log(f"Provisioned Colab `{gpu}` session `{SESSION}`!")
                return True
            chk2 = run_cmd([COLAB_BIN, "sessions"], timeout=90)
            if session_is_listed(chk2.stdout + chk2.stderr):
                log(f"Session `{SESSION}` active after create check!")
                return True
            if wait_round == 0:
                log(f"Attempt `{gpu}` returned: {out.splitlines()[-1] if out else 'busy'}")
        wait_round += 1
        if wait_round == 1 or wait_round % 4 == 0:
            log(f"Colab GPU slots temporarily full; polling every 45s to auto-claim G4/A100 for `{SESSION}` (round {wait_round})...")
        time.sleep(45)


def stop_ft_session():
    log(f"Stopping Colab session `{SESSION}` immediately to avoid idle burn...")
    r = run_cmd([COLAB_BIN, "stop", "-s", SESSION], timeout=120)
    log(f"Stopped `{SESSION}`: {(r.stdout + r.stderr).strip()}")


def main():
    max_steps = 40000
    wait_for_4desc_csvs_ready()

    while True:
        step_txt = os.path.join(LOCAL_CKPT_DIR, "latest_step.txt")
        if os.path.exists(step_txt):
            parts = open(step_txt).read().strip().split()
            if parts and int(parts[0]) >= max_steps:
                log(f"4-aspect fine-tuning already reached {parts[0]}/{max_steps} locally! Exiting cleanly.")
                return

        wait_and_provision_colab_gpu()

        try:
            colab_exec("import os; os.makedirs('/content/acm26_llama32_4desc/manifests', exist_ok=True); print('OK')", timeout=60)
            log("Installing/verifying `peft`, `transformers>=4.57.0`, `scipy` on Colab VM...")
            dep_py = (
                "import subprocess\n"
                "r = subprocess.run(\"pip uninstall -y torchao && pip install -q -U 'transformers>=4.57.0' peft accelerate scipy huggingface_hub requests pillow\", shell=True, capture_output=True, text=True)\n"
                "print('DEP_RC=', r.returncode, r.stderr[-300:])\n"
            )
            dr = colab_exec(dep_py, timeout=300)
            log("Deps check: " + (dr.stdout or "").strip())

            upload_file(WORKER_LOCAL, "/content/acm26_llama32_4desc/remote_acm26_llama32_finetune.py")
            upload_file(SYN_4DESC_CSV, "/content/acm26_llama32_4desc/manifests/synartifact_4desc_sft.csv")
            upload_file(HADM_4DESC_CSV, "/content/acm26_llama32_4desc/manifests/hadm_4desc_sft.csv")

            local_tar = os.path.join(LOCAL_CKPT_DIR, "ckpt_sync.tar.gz")
            if os.path.exists(local_tar) and os.path.getsize(local_tar) > 1024:
                log("Uploading existing 4-desc checkpoint tarball for seamless step resume...")
                upload_file(local_tar, "/content/acm26_llama32_4desc/ckpt_sync.tar.gz", compress=False)
                colab_exec(
                    "import os, tarfile\n"
                    "os.makedirs('/content/acm26_llama32_4desc/checkpoints', exist_ok=True)\n"
                    "with tarfile.open('/content/acm26_llama32_4desc/ckpt_sync.tar.gz', 'r:gz') as tf:\n"
                    "    tf.extractall('/content/acm26_llama32_4desc/checkpoints')\n"
                    "os.remove('/content/acm26_llama32_4desc/ckpt_sync.tar.gz')\n"
                    "print('RESUME_UNPACKED')\n",
                    timeout=90,
                )

            hf_token = open(HF_TOKEN_FILE).read().strip() if os.path.exists(HF_TOKEN_FILE) else ""
            launch_py = f"""
import os, shutil, subprocess
if os.path.exists('/content/acm26_llama32_4desc/finetune.done'):
    os.remove('/content/acm26_llama32_4desc/finetune.done')
env = os.environ.copy()
if shutil.disk_usage('/dev/shm').free > 28 * (1024**3):
    os.makedirs('/dev/shm/hf_cache', exist_ok=True)
    env['HF_HOME'] = '/dev/shm/hf_cache'
env['HF_TOKEN'] = {repr(hf_token)}
env['HUGGING_FACE_HUB_TOKEN'] = {repr(hf_token)}
env['PYTHONUNBUFFERED'] = '1'
env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
cmd = [
    'python3', '-u', '/content/acm26_llama32_4desc/remote_acm26_llama32_finetune.py',
    '--work_dir', '/content/acm26_llama32_4desc',
    '--syn_csv', '/content/acm26_llama32_4desc/manifests/synartifact_4desc_sft.csv',
    '--hadm_csv', '/content/acm26_llama32_4desc/manifests/hadm_4desc_sft.csv',
    '--desc_col', 'raw_4desc',
    '--max_steps', '{max_steps}',
    '--lr', '1e-5',
    '--lora_r', '4',
    '--lora_alpha', '32',
    '--val_every', '2000',
    '--ckpt_every', '1000',
]
logf = open('/content/acm26_llama32_4desc/train.log', 'w')
p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
with open('/content/acm26_llama32_4desc/train.pid', 'w') as pf:
    pf.write(str(p.pid))
print('LAUNCHED_PID=' + str(p.pid))
"""
            lr_res = colab_exec(launch_py, timeout=65)
            log("Remote 4-aspect fine-tuning worker launched: " + (lr_res.stdout + lr_res.stderr).strip())

            log_offset = 0
            last_synced_step = -1
            finished_all = False

            while True:
                time.sleep(25)
                poll_py = f"""
import os
pid = int(open('/content/acm26_llama32_4desc/train.pid').read().strip())
done = os.path.exists('/content/acm26_llama32_4desc/finetune.done')
alive = False
if os.path.exists(f'/proc/{{pid}}/status'):
    st = open(f'/proc/{{pid}}/status', 'r', errors='ignore').read()
    cmdl = open(f'/proc/{{pid}}/cmdline', 'rb').read() if os.path.exists(f'/proc/{{pid}}/cmdline') else b''
    if ('State:\\tZ' not in st) and len(cmdl) > 0:
        alive = True
step_str = '-1'
if os.path.exists('/content/acm26_llama32_4desc/checkpoints/latest_step.txt'):
    step_str = open('/content/acm26_llama32_4desc/checkpoints/latest_step.txt').read().strip().split()[0]
data = ''
sz = {log_offset}
if os.path.exists('/content/acm26_llama32_4desc/train.log'):
    with open('/content/acm26_llama32_4desc/train.log', 'r', errors='ignore') as f:
        f.seek({log_offset})
        data = f.read(65000)
        sz = f.tell()
print(f'ALIVE={{alive}} DONE={{done}} STEP={{step_str}} POS={{sz}}')
print('---LOG---')
print(data, end='')
"""
                pr = colab_exec(poll_py, timeout=75)
                if pr.returncode != 0 and "not found" in (pr.stderr or "").lower():
                    log("WARNING: Colab session disconnected/preempted; will re-provision and auto-resume from synced checkpoint.")
                    break

                out = pr.stdout or ""
                if "ALIVE=" in out and "---LOG---" in out:
                    hdr, body = out.split("---LOG---\n", 1) if "---LOG---\n" in out else out.split("---LOG---", 1)
                    alive = "ALIVE=True" in hdr
                    done = "DONE=True" in hdr
                    rem_step = -1
                    for tok in hdr.split():
                        if tok.startswith("POS="):
                            log_offset = int(tok.split("=")[1])
                        elif tok.startswith("STEP="):
                            try:
                                rem_step = int(tok.split("=")[1])
                            except ValueError:
                                pass
                    for ln in body.replace("\r", "\n").splitlines():
                        if ln.strip():
                            log(f"[GPU] {ln.strip()}")

                    if rem_step > last_synced_step and rem_step >= 0:
                        if sync_remote_checkpoints_to_local():
                            last_synced_step = rem_step

                    if done:
                        log("Remote 4-desc worker completed all 40,000 steps! Performing final checkpoint sync...")
                        sync_remote_checkpoints_to_local()
                        finished_all = True
                        break

                    if not alive:
                        log("ERROR/EXIT: Remote 4-desc worker exited before `finetune.done`. Syncing any checkpoint...")
                        sync_remote_checkpoints_to_local()
                        sys.exit(1)

            if finished_all:
                log(f"SUCCESS: 4-Aspect fine-tuned Llama-3.2-11B checkpoints saved to {LOCAL_CKPT_DIR}!")
                return
        except Exception as e:
            log(f"WARNING: Setup/upload interrupted ({e}); will clean up session and auto-retry in 15s...")
            time.sleep(15)
        finally:
            stop_ft_session()


if __name__ == "__main__":
    main()
