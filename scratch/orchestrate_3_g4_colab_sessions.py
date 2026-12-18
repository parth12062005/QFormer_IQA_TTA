#!/usr/bin/env python3
"""
3-VLM-on-3-G4 Google Colab Orchestrator (96 GB Blackwell Dynamic VRAM Saturation + Prompt-Conditioned Bipolar Rubric):
- Runs 3 distinct orthogonal VLM families in parallel across the 3 dedicated 96 GB Colab G4 GPUs:
    * G4 #1 (`g4-pixtral`)  -> `Qwen/Qwen3-VL-8B-Instruct`          ([0:32269] -> evalmi_train_32k_prompted_Qwen3-VL-8B.csv)
    * G4 #2 (`g4-llama32`)  -> `meta-llama/Llama-3.2-11B-Vision`    ([0:22500] -> shard_prompted_llama32_0_22500.csv)
    * G4 #3 (`g4-pixtral2`) -> `mistral-community/pixtral-12b`      ([0:25500] -> shard_prompted_pixtral_0_25500.csv)
- Once the fastest G4 finishes its primary model, it automatically work-steals pending tail shards
  (`PIXTRAL_S2 [25500:32269]`, `LLAMA_S2 [22500:29000]`, `LLAMA_S3 [29000:32269]`) while Local 32 GB V100
  simultaneously accelerates `LLAMA_S3 [29000:32269]`.
- Uses 100% SSH-free chunked gzip+base64 `colab exec` transfers, stops every Colab VM immediately upon completion
  (`0.00/hr`), certifies `32,269 / 32,269` (`100.000%` strict regex) across all 3 models, and synthesizes
  `evalmi_train_32k_prompted_ClauseVote_Quorum.csv`.
"""

import os
import sys
import gzip
import base64
import time
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from colab_remote_zero_cot_worker import is_strict_valid_row

COLAB_BIN = "/home/ovais/.local/bin/colab"
TRAIN_CSV = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv"
LOCAL_WORKER = "/home/ovais/QFormer_IQA_TTA/scratch/colab_remote_zero_cot_worker.py"
MERGER_SCRIPT = "/home/ovais/QFormer_IQA_TTA/scratch/merge_3family_zero_cot_quorum.py"
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_train_32k_zero_cot"
HF_TOKEN_FILE = "/home/ovais/.cache/huggingface/token"

EXPECTED_ROWS = 32269

QWEN_FINAL = os.path.join(OUT_DIR, "evalmi_train_32k_prompted_Qwen3-VL-8B.csv")
LLAMA_FINAL = os.path.join(OUT_DIR, "evalmi_train_32k_prompted_Llama-3.2-11B.csv")
PIXTRAL_FINAL = os.path.join(OUT_DIR, "evalmi_train_32k_prompted_Pixtral-12B.csv")
LLAMA_FULL_DONE_FLAG = os.path.join(OUT_DIR, "evalmi_train_32k_prompted_Llama-3.2-11B.certified.done")

LLAMA_S1 = os.path.join(OUT_DIR, "shard_prompted_llama32_0_22500.csv")
LLAMA_S2 = os.path.join(OUT_DIR, "shard_prompted_llama32_22500_29000.csv")
LLAMA_S3_LOCAL = os.path.join(OUT_DIR, "shard_prompted_llama32_29000_32269.csv")
LLAMA_S3_COLAB = os.path.join(OUT_DIR, "shard_prompted_llama32_29000_32269_colab.csv")

PIXTRAL_S1 = os.path.join(OUT_DIR, "shard_prompted_pixtral_0_25500.csv")
PIXTRAL_S2A = os.path.join(OUT_DIR, "shard_prompted_pixtral_25500_28885.csv")
PIXTRAL_S2B = os.path.join(OUT_DIR, "shard_prompted_pixtral_28885_32269.csv")

colab_admin_lock = threading.Lock()
session_locks = {}
session_meta_lock = threading.Lock()
print_lock = threading.Lock()
active_sessions = set()


def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with print_lock:
        print(f"[{ts}] {msg}", flush=True)


class LogTqdmStream:
    def __init__(self, label: str):
        self.label = label

    def write(self, s: str):
        s_clean = s.replace("\r", "").strip()
        if s_clean:
            ts = time.strftime("%H:%M:%S")
            with print_lock:
                sys.stdout.write(f"[{ts}] [{self.label}] {s_clean}\n")
                sys.stdout.flush()

    def flush(self):
        with print_lock:
            sys.stdout.flush()


def get_sess_lock(session_name: str) -> threading.Lock:
    with session_meta_lock:
        if session_name not in session_locks:
            session_locks[session_name] = threading.Lock()
        return session_locks[session_name]


def detach_stale_orchestrators():
    my_pid = os.getpid()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == my_pid:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmdline = f.read().decode("utf-8", errors="ignore")
            if "orchestrate_3_g4_colab_sessions.py" in cmdline:
                log(f"Detaching previous orchestrator supervisor PID {pid} via SIGKILL...")
                os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    time.sleep(1)


def run_pg_cmd(cmd: list, timeout: int = 90, input_text: str = None) -> subprocess.CompletedProcess:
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
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
        try:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait(timeout=5)
        except Exception:
            pass
        return subprocess.CompletedProcess(cmd, 124, "", f"TimeoutExpired after {timeout}s")


def run_colab_admin(args: list, timeout: int = 240) -> subprocess.CompletedProcess:
    with colab_admin_lock:
        return run_pg_cmd([COLAB_BIN] + args, timeout=timeout)


def colab_exec_py(session_name: str, py_code: str, timeout: int = 60) -> subprocess.CompletedProcess:
    with get_sess_lock(session_name):
        inner_to = max(15, timeout - 10)
        return run_pg_cmd([COLAB_BIN, "exec", "-s", session_name, "--timeout", str(inner_to)], timeout=timeout, input_text=py_code)


def upload_file_via_exec(session_name: str, local_path: str, remote_path: str, retries: int = 4):
    with open(local_path, "rb") as f:
        raw_bytes = f.read()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
    b64_str = base64.b64encode(gz_bytes).decode("ascii")
    chunk_len = 900_000
    chunks = [b64_str[i : i + chunk_len] for i in range(0, len(b64_str), chunk_len)] or [""]
    fname = os.path.basename(local_path)
    tmp_gz = f"{remote_path}.upload.gz"

    pbar = tqdm(
        total=len(raw_bytes),
        desc=f"EXEC-UP {fname}",
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        ascii=True,
        mininterval=0.05,
        file=LogTqdmStream(f"{session_name} UPLOAD"),
    )
    try:
        for idx, ch in enumerate(chunks):
            mode = "wb" if idx == 0 else "ab"
            py = (
                "import base64\n"
                f"with open({repr(tmp_gz)}, {repr(mode)}) as f:\n"
                f"    f.write(base64.b64decode({repr(ch)}))\n"
                "print('CHUNK_OK')\n"
            )
            ok = False
            for att in range(1, retries + 1):
                r = colab_exec_py(session_name, py, timeout=75)
                if r.returncode == 0 and "CHUNK_OK" in (r.stdout or ""):
                    ok = True
                    break
                time.sleep(2 * att)
            if not ok:
                raise RuntimeError(f"[{session_name}] Failed uploading chunk {idx+1}/{len(chunks)} of {fname}")
            est_raw = len(raw_bytes) if idx == len(chunks) - 1 else int(len(raw_bytes) / len(chunks))
            pbar.update(min(est_raw, len(raw_bytes) - pbar.n))

        fin_py = (
            "import gzip, os\n"
            f"with gzip.open({repr(tmp_gz)}, 'rb') as fin, open({repr(remote_path + '.tmp')}, 'wb') as fout:\n"
            "    fout.write(fin.read())\n"
            f"os.replace({repr(remote_path + '.tmp')}, {repr(remote_path)})\n"
            f"os.remove({repr(tmp_gz)})\n"
            f"print('UNZIP_OK=' + str(os.path.getsize({repr(remote_path)})))\n"
        )
        r_fin = colab_exec_py(session_name, fin_py, timeout=75)
        if f"UNZIP_OK={len(raw_bytes)}" not in (r_fin.stdout or ""):
            raise RuntimeError(f"[{session_name}] Upload size mismatch for {fname}: {r_fin.stdout} {r_fin.stderr}")
    finally:
        pbar.close()


def download_file_via_exec(session_name: str, remote_path: str, local_path: str, retries: int = 4) -> bool:
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    remote_gz = f"{remote_path}.dl.gz"
    prep_py = (
        "import os, gzip, shutil\n"
        f"if not os.path.exists({repr(remote_path)}):\n"
        "    print('DL_MISSING')\n"
        "else:\n"
        f"    with open({repr(remote_path)}, 'rb') as fin, gzip.open({repr(remote_gz)}, 'wb', compresslevel=6) as fout:\n"
        "        shutil.copyfileobj(fin, fout)\n"
        f"    print('DL_GZ_SIZE=' + str(os.path.getsize({repr(remote_gz)})))\n"
    )
    gz_size = -1
    for att in range(1, retries + 1):
        r = colab_exec_py(session_name, prep_py, timeout=75)
        out = r.stdout or ""
        if "DL_MISSING" in out:
            return False
        for ln in out.splitlines():
            if ln.startswith("DL_GZ_SIZE="):
                gz_size = int(ln.split("=", 1)[1].strip())
                break
        if gz_size >= 0:
            break
        time.sleep(2 * att)
    if gz_size < 0:
        return False

    chunk_bytes = 900_000
    buf = bytearray()
    offset = 0
    while offset < gz_size:
        read_py = (
            "import base64\n"
            f"with open({repr(remote_gz)}, 'rb') as f:\n"
            f"    f.seek({offset})\n"
            f"    data = f.read({chunk_bytes})\n"
            "print('B64_BEGIN:' + base64.b64encode(data).decode('ascii') + ':B64_END')\n"
        )
        got = None
        for att in range(1, retries + 1):
            r = colab_exec_py(session_name, read_py, timeout=75)
            out = r.stdout or ""
            if "B64_BEGIN:" in out and ":B64_END" in out:
                b64_part = out.split("B64_BEGIN:", 1)[1].split(":B64_END", 1)[0].strip()
                got = base64.b64decode(b64_part)
                break
            time.sleep(2 * att)
        if got is None:
            return False
        buf.extend(got)
        offset += len(got)
        if len(got) == 0:
            break

    colab_exec_py(session_name, f"import os\nif os.path.exists({repr(remote_gz)}): os.remove({repr(remote_gz)})\n", timeout=30)
    try:
        raw_out = gzip.decompress(bytes(buf))
        tmp_local = f"{local_path}.part.{os.getpid()}.{threading.get_ident()}"
        with open(tmp_local, "wb") as f:
            f.write(raw_out)
        os.replace(tmp_local, local_path)
        return True
    except Exception as e:
        log(f"[{session_name}] Decompress error for {remote_path}: {e}")
        return False


def stop_session_safe(session_name: str):
    try:
        log(f"[{session_name}] Stopping Colab VM immediately to prevent idle compute-unit burn...")
        res = run_colab_admin(["stop", "-s", session_name], timeout=120)
        active_sessions.discard(session_name)
        log(f"[{session_name}] Stopped: {(res.stdout + res.stderr).strip()}")
    except Exception as e:
        log(f"[{session_name}] Warning during stop: {e}")


def ensure_gpu_session(session_name: str, existing_text: str, gpu_prefs=("G4", "A100"), max_attempts: int = 2) -> bool:
    if session_name in existing_text:
        active_sessions.add(session_name)
        st = run_colab_admin(["status", "-s", session_name], timeout=90)
        log(f"[{session_name}] Reusing warm active Colab session:\n{(st.stdout + st.stderr).strip()}")
        return True

    for gpu_type in gpu_prefs:
        for attempt in range(1, max_attempts + 1):
            log(f"[{session_name}] Provisioning Colab {gpu_type} runtime (attempt {attempt}/{max_attempts})...")
            res = run_colab_admin(["new", "-s", session_name, "--gpu", gpu_type], timeout=240)
            out = (res.stdout + "\n" + res.stderr).strip()
            if res.returncode == 0:
                active_sessions.add(session_name)
                st = run_colab_admin(["status", "-s", session_name], timeout=90)
                log(f"[{session_name}] Provisioned {gpu_type} OK:\n{(st.stdout + st.stderr).strip()}")
                return True
            chk = run_colab_admin(["sessions"], timeout=90)
            if session_name in (chk.stdout + chk.stderr):
                active_sessions.add(session_name)
                return True
            log(f"[{session_name}] Could not allocate {gpu_type} (rc={res.returncode}): {out}")
            if "limit" in out.lower() or "quota" in out.lower() or "precondition" in out.lower():
                return False
            time.sleep(3)
    return False


def ensure_hf_disk_space_for_family(session_name: str, target_family: str):
    """Frees cached weights of OTHER VLM families if disk or /dev/shm has < 35 GiB free."""
    keep_sub = {"qwen3": "Qwen3-VL", "llama32": "Llama-3.2", "pixtral": "pixtral"}[target_family]
    py = f"""
import os, shutil, glob
c_free = shutil.disk_usage('/content').free / (1024**3)
s_free = shutil.disk_usage('/dev/shm').free / (1024**3)
for hub_dir in ('/root/.cache/huggingface/hub', '/dev/shm/hf_cache/hub'):
    if os.path.isdir(hub_dir) and (c_free < 42.0 or s_free < 30.0):
        for entry in glob.glob(os.path.join(hub_dir, 'models--*')):
            if {repr(keep_sub.lower())} not in os.path.basename(entry).lower():
                shutil.rmtree(entry, ignore_errors=True)
c_free2 = shutil.disk_usage('/content').free / (1024**3)
s_free2 = shutil.disk_usage('/dev/shm').free / (1024**3)
print(f'DISK_OK content_free={{c_free2:.1f}}G shm_free={{s_free2:.1f}}G')
"""
    r = colab_exec_py(session_name, py, timeout=45)
    log(f"[{session_name}] {(r.stdout or '').strip()}")


def stage_vm_environment(session_name: str, is_warm_reuse: bool):
    live_chk = colab_exec_py(
        session_name,
        "import os\n"
        "live = []\n"
        "for e in os.listdir('/proc'):\n"
        "    if e.isdigit():\n"
        "        try:\n"
        "            st = open(f'/proc/{e}/status', 'r', errors='ignore').read()\n"
        "            if any(ln.startswith('State:\\tZ') for ln in st.splitlines()):\n"
        "                continue\n"
        "            cmd = open(f'/proc/{e}/cmdline', 'rb').read().decode('utf-8', 'ignore')\n"
        "            if 'colab_remote_zero_cot_worker.py' in cmd:\n"
        "                live.append(e)\n"
        "        except Exception:\n"
        "            pass\n"
        "print('LIVE_PIDS=' + ','.join(live))\n",
        timeout=35,
    )
    live_pids = ""
    for ln in (live_chk.stdout or "").splitlines():
        if ln.startswith("LIVE_PIDS="):
            live_pids = ln.split("=", 1)[1].strip()
    if live_pids:
        log(f"[{session_name}] Active remote GPU worker(s) ({live_pids}) running — preserving live process without interruption!")
        return

    log(f"[{session_name}] Uploading prompt-conditioned 96GB-auto-calibrating worker script...")
    upload_file_via_exec(session_name, LOCAL_WORKER, "/content/colab_remote_zero_cot_worker.py")
    chk = colab_exec_py(
        session_name,
        "import os; print('PRESENT' if os.path.exists('/content/evalmi_train_full_gen_responses_PT1.csv') else 'MISSING')\n",
        timeout=30,
    )
    if "PRESENT" not in (chk.stdout or ""):
        upload_file_via_exec(session_name, TRAIN_CSV, "/content/evalmi_train_full_gen_responses_PT1.csv")

    pkg_chk = colab_exec_py(
        session_name,
        "try:\n"
        "    import transformers, stream_unzip\n"
        "    from transformers import Qwen3VLForConditionalGeneration, MllamaForConditionalGeneration, LlavaForConditionalGeneration\n"
        "    print('DEPS_READY')\n"
        "except Exception as e:\n"
        "    print('DEPS_MISSING', e)\n",
        timeout=35,
    )
    if "DEPS_READY" not in (pkg_chk.stdout or ""):
        log(f"[{session_name}] Upgrading transformers, accelerate, huggingface_hub, stream-unzip & tqdm...")
        inst = colab_exec_py(
            session_name,
            "import subprocess\n"
            "r = subprocess.run(\"pip install -q -U 'transformers>=4.57.0' accelerate huggingface_hub requests pillow pandas tqdm safetensors sentencepiece protobuf stream-unzip\", shell=True, capture_output=True, text=True)\n"
            "print('RC=', r.returncode, r.stderr[-400:])\n",
            timeout=300,
        )
        log(f"[{session_name}] {inst.stdout.strip()}")


def count_strict_rows(csv_path: str, strict_resume_mode: bool = False) -> tuple:
    if not os.path.exists(csv_path):
        return 0, 0
    try:
        df = pd.read_csv(csv_path).drop_duplicates("image_name", keep="last")
        ok = sum(1 for r in df.to_dict("records") if is_strict_valid_row(r, reject_long_unpunctuated_resume=strict_resume_mode))
        return len(df), ok
    except Exception:
        return 0, 0


def execute_shard_on_vm(
    session_name: str,
    family: str,
    start_idx: int,
    end_idx: int,
    local_shard_csv: str,
    hf_token: str,
    batch_size_override: int = 0,
):
    expected_shard_n = end_idx - start_idx
    tag = f"prompted_{family}_{start_idx}_{end_idx}"
    remote_csv = f"/content/out_{tag}.csv"
    remote_prog = f"/content/out_{tag}.csv.progress.json"
    remote_log = f"/content/worker_{tag}.log"

    for shard_pass in range(2):
        tot_cert, ok_cert = count_strict_rows(local_shard_csv, strict_resume_mode=False)
        if tot_cert == expected_shard_n and ok_cert == expected_shard_n:
            log(f"[{session_name}:{tag}] Already 100.000% complete locally ({ok_cert}/{expected_shard_n})!")
            return

        # Seamless reattach check: see if this exact shard worker is already running on the remote GPU (ignoring zombies)!
        reattach_py = f"""
import os
matched_pid = ''
for e in os.listdir('/proc'):
    if e.isdigit():
        try:
            st = open(f'/proc/{{e}}/status', 'r', errors='ignore').read()
            if any(ln.startswith('State:\\tZ') for ln in st.splitlines()):
                continue
            cmd = open(f'/proc/{{e}}/cmdline', 'rb').read().decode('utf-8', 'ignore')
            if 'colab_remote_zero_cot_worker.py' in cmd and {repr(remote_csv)} in cmd:
                matched_pid = e
                break
        except Exception:
            pass
print('REATTACH_PID=' + matched_pid)
print('REMOTE_CSV_EXISTS=' + ('1' if os.path.exists({repr(remote_csv)}) else '0'))
"""
        ra = colab_exec_py(session_name, reattach_py, timeout=35)
        pid = ""
        remote_csv_exists = False
        for ln in (ra.stdout or "").splitlines():
            if ln.startswith("REATTACH_PID="):
                pid = ln.split("=", 1)[1].strip()
            elif ln.startswith("REMOTE_CSV_EXISTS="):
                remote_csv_exists = ln.split("=", 1)[1].strip() == "1"

        if pid:
            log(f"[{session_name}] Reattached seamlessly to live remote worker {tag} (PID {pid}) — zero GPU downtime!")
        else:
            if remote_csv_exists:
                log(f"[{session_name}:{tag}] Found existing remote checkpoint {remote_csv}; syncing down before resume check...")
                tmp_remote_sync = local_shard_csv + ".remote_sync"
                if download_file_via_exec(session_name, remote_csv, tmp_remote_sync, retries=3):
                    tot_rem, ok_rem = count_strict_rows(tmp_remote_sync, strict_resume_mode=False)
                    tot_loc, ok_loc = count_strict_rows(local_shard_csv, strict_resume_mode=False)
                    if ok_rem >= ok_loc:
                        os.replace(tmp_remote_sync, local_shard_csv)
                    elif os.path.exists(tmp_remote_sync):
                        os.remove(tmp_remote_sync)
                tot_cert, ok_cert = count_strict_rows(local_shard_csv, strict_resume_mode=False)
                if tot_cert == expected_shard_n and ok_cert == expected_shard_n:
                    log(f"[{session_name}:{tag}] Remote checkpoint already reached 100.000% ({ok_cert}/{expected_shard_n})!")
                    return

            colab_exec_py(
                session_name,
                "import subprocess, time\n"
                "subprocess.run('pkill -9 -f colab_remote_zero_cot_worker.py || true', shell=True)\n"
                "time.sleep(1)\n",
                timeout=35,
            )
            upload_file_via_exec(session_name, LOCAL_WORKER, "/content/colab_remote_zero_cot_worker.py")
            ensure_hf_disk_space_for_family(session_name, family)

            tot_existing, ok_existing = count_strict_rows(local_shard_csv, strict_resume_mode=True)
            if tot_existing > 0 and os.path.exists(local_shard_csv):
                log(f"[{session_name}:{tag}] Uploading seed CSV ({tot_existing} rows, {ok_existing} strict_ok) via colab exec...")
                upload_file_via_exec(session_name, local_shard_csv, remote_csv)

            launch_py = f"""
import os, shutil, subprocess
env = os.environ.copy()
if os.path.isdir('/dev/shm/hf_cache') and shutil.disk_usage('/dev/shm').free > 24 * (1024**3):
    env['HF_HOME'] = '/dev/shm/hf_cache'
env['HF_TOKEN'] = {repr(hf_token)}
env['HUGGING_FACE_HUB_TOKEN'] = {repr(hf_token)}
env['TOKENIZERS_PARALLELISM'] = 'false'
log_f = open({repr(remote_log)}, 'w')
cmd = [
    'python3', '-u', '/content/colab_remote_zero_cot_worker.py',
    '--model_family', {repr(family)},
    '--zip_path', '/content/AIGI2025.zip',
    '--manifest_csv', '/content/evalmi_train_full_gen_responses_PT1.csv',
    '--start_idx', '{start_idx}',
    '--end_idx', '{end_idx}',
    '--batch_size', '{batch_size_override}',
    '--max_new_tokens', '260',
    '--num_workers', '8',
    '--out_csv', {repr(remote_csv)},
    '--progress_json', {repr(remote_prog)},
]
p = subprocess.Popen(
    cmd,
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    env=env,
    start_new_session=True,
)
print('LAUNCHED_PID=' + str(p.pid))
"""
            res = colab_exec_py(session_name, launch_py, timeout=45)
            for ln in (res.stdout or "").splitlines():
                if "LAUNCHED_PID=" in ln:
                    pid = ln.split("LAUNCHED_PID=")[-1].strip()
            if not pid:
                raise RuntimeError(f"[{session_name}] Failed to launch {tag}: {res.stdout} {res.stderr}")
            log(f"[{session_name}] Launched {tag} worker (PID {pid}, dynamic 96GB VRAM auto-calibration)...")

        local_log_copy = os.path.join(OUT_DIR, f"remote_{tag}.log")
        last_sync_time = time.time()
        seen_log_lines = 0

        while True:
            time.sleep(20)
            poll_py = f"""
import os, json
alive = False
st_path = f'/proc/{pid}/status'
if os.path.exists(st_path):
    try:
        st_txt = open(st_path, 'r', errors='ignore').read()
        is_zombie = any(ln.startswith('State:\\tZ') for ln in st_txt.splitlines())
        cmd_txt = open(f'/proc/{pid}/cmdline', 'rb').read().strip()
        alive = (not is_zombie) and bool(cmd_txt)
    except Exception:
        alive = False
if alive and os.path.exists({repr(remote_prog)}):
    try:
        pj = json.load(open({repr(remote_prog)}, 'r'))
        if pj.get('status') == 'completed':
            alive = False
    except Exception:
        pass
print('STATE=' + ('ALIVE' if alive else 'EXITED'))
if os.path.exists({repr(remote_log)}):
    with open({repr(remote_log)}, 'r', errors='replace') as f:
        lines = f.readlines()
    print('TOTAL_LINES=' + str(len(lines)))
    for ln in lines[{seen_log_lines}:][-8:]:
        print('LOG:' + ln.rstrip())
"""
            pr = colab_exec_py(session_name, poll_py, timeout=40)
            out_lines = (pr.stdout or "").splitlines()
            state_str = "UNKNOWN"
            for ln in out_lines:
                if ln.startswith("STATE="):
                    state_str = ln.split("=", 1)[1].strip()
                elif ln.startswith("TOTAL_LINES="):
                    try:
                        seen_log_lines = int(ln.split("=", 1)[1].strip())
                    except ValueError:
                        pass
                elif ln.startswith("LOG:"):
                    msg_ln = ln[4:].strip()
                    if msg_ln:
                        log(f"[{session_name}] {msg_ln}")

            if time.time() - last_sync_time > 540:
                last_sync_time = time.time()
                download_file_via_exec(session_name, remote_csv, local_shard_csv, retries=2)

            if state_str == "EXITED":
                break

        download_file_via_exec(session_name, remote_log, local_log_copy, retries=2)
        if not download_file_via_exec(session_name, remote_csv, local_shard_csv, retries=4):
            raise RuntimeError(f"[{session_name}:{tag}] Could not download final {remote_csv}")
        download_file_via_exec(session_name, remote_prog, local_shard_csv + ".progress.json", retries=2)

        tot_final, ok_final = count_strict_rows(local_shard_csv, strict_resume_mode=False)
        if tot_final == expected_shard_n and ok_final == expected_shard_n:
            log(f"[{session_name}:{tag}] CERTIFIED 100.000% COMPLETE: {ok_final}/{expected_shard_n} strict-regex rows saved to {local_shard_csv}!")
            return

        if shard_pass == 0 and ok_final > 0:
            log(f"[{session_name}:{tag}] Stage-1 checkpoint has {ok_final}/{expected_shard_n} strict_ok; auto-resuming Stage-2/3 with patched worker...")
            continue

        tail_txt = ""
        if os.path.exists(local_log_copy):
            with open(local_log_copy) as lf:
                tail_txt = lf.read()[-1800:]
        raise RuntimeError(
            f"[{session_name}:{tag}] Shard exited with rows={tot_final}/{expected_shard_n}, strict_ok={ok_final}/{expected_shard_n}! Tail:\n{tail_txt}"
        )


def merge_and_certify_full_csv(manifest_df: pd.DataFrame, shard_paths: list, final_csv_path: str, label: str):
    dfs = []
    for sp in shard_paths:
        if os.path.exists(sp):
            dfs.append(pd.read_csv(sp))
    assert dfs, f"No shard CSVs found for {label}"
    cat = pd.concat(dfs, ignore_index=True)
    cat["_strict"] = [is_strict_valid_row(r, reject_long_unpunctuated_resume=False) for r in cat.to_dict("records")]
    cat = cat.sort_values(by=["_strict"], ascending=True).drop_duplicates("image_name", keep="last").drop(columns=["_strict"])

    order_map = {nm: idx for idx, nm in enumerate(manifest_df["image_name"].astype(str).tolist())}
    cat = cat[cat["image_name"].astype(str).isin(order_map)].copy()
    cat["_ord"] = cat["image_name"].astype(str).map(order_map)
    cat = cat.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    strict_cnt = sum(1 for r in cat.to_dict("records") if is_strict_valid_row(r, reject_long_unpunctuated_resume=False))
    if len(cat) != EXPECTED_ROWS or strict_cnt != EXPECTED_ROWS:
        raise RuntimeError(f"[{label}] Merge audit failed: len={len(cat)}/{EXPECTED_ROWS}, strict_ok={strict_cnt}/{EXPECTED_ROWS}")

    tmp = final_csv_path + ".tmp"
    cat.to_csv(tmp, index=False)
    os.replace(tmp, final_csv_path)
    log(f"[{label}] FULL 32,269-ROW CSV CERTIFIED AT 100.000% STRICT REGEX -> {final_csv_path}")


def main():
    detach_stale_orchestrators()
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest_df = pd.read_csv(TRAIN_CSV)

    with open(HF_TOKEN_FILE) as f:
        hf_token = f.read().strip()

    existing_res = run_colab_admin(["sessions"], timeout=90)
    existing_text = (existing_res.stdout + "\n" + existing_res.stderr)
    log(f"Existing server sessions check:\n{existing_text.strip()}")

    _, ok_qwen = count_strict_rows(QWEN_FINAL, strict_resume_mode=False)
    _, ok_l1 = count_strict_rows(LLAMA_S1, strict_resume_mode=False)
    _, ok_l2 = count_strict_rows(LLAMA_S2, strict_resume_mode=False)
    _, ok_l3 = count_strict_rows(LLAMA_S3_LOCAL, strict_resume_mode=False)
    _, ok_l3c = count_strict_rows(LLAMA_S3_COLAB, strict_resume_mode=False)
    _, ok_p1 = count_strict_rows(PIXTRAL_S1, strict_resume_mode=False)
    _, ok_p2a = count_strict_rows(PIXTRAL_S2A, strict_resume_mode=False)
    _, ok_p2b = count_strict_rows(PIXTRAL_S2B, strict_resume_mode=False)

    need_s2 = ok_l2 < (29000 - 22500)
    need_p2a = ok_p2a < (28885 - 25500)
    need_p2b = ok_p2b < (32269 - 28885)
    need_l3 = max(ok_l3, ok_l3c) < (32269 - 29000)
    any_shared_tail = need_s2 or need_p2a or need_p2b or need_l3

    need_qwen_vm = (ok_qwen < EXPECTED_ROWS) or any_shared_tail
    need_llama_vm = (ok_l1 < 22500) or any_shared_tail
    need_pix_vm = (ok_p1 < 25500) or any_shared_tail

    g4_qwen_warm = "g4-pixtral" in existing_text and "g4-pixtral2" not in existing_text.replace("g4-pixtral2", "")
    g4_llama_warm = "g4-llama32" in existing_text
    g4_pix_warm = "g4-pixtral2" in existing_text

    has_qwen_vm = ensure_gpu_session("g4-pixtral", existing_text, gpu_prefs=("G4", "A100"), max_attempts=2) if need_qwen_vm else True
    has_llama_vm = ensure_gpu_session("g4-llama32", existing_text, gpu_prefs=("G4", "A100"), max_attempts=2) if need_llama_vm else True
    has_pix_vm = ensure_gpu_session("g4-pixtral2", existing_text, gpu_prefs=("G4", "A100"), max_attempts=2) if need_pix_vm else True

    if not (has_qwen_vm and has_llama_vm and has_pix_vm):
        raise RuntimeError(f"Expected required G4 sessions: qwen_vm={has_qwen_vm}, llama_vm={has_llama_vm}, pix_vm={has_pix_vm}")

    sched_lock = threading.Lock()
    llama_s2_pending = [need_s2]
    pixtral_s2a_pending = [need_p2a]
    pixtral_s2b_pending = [need_p2b]
    llama_s3_pending = [need_l3]

    def drain_shared_work(sess: str):
        while True:
            task = None
            with sched_lock:
                if llama_s2_pending[0]:
                    llama_s2_pending[0] = False
                    task = "llama_s2"
                elif pixtral_s2a_pending[0]:
                    pixtral_s2a_pending[0] = False
                    task = "pixtral_s2a"
                elif pixtral_s2b_pending[0]:
                    pixtral_s2b_pending[0] = False
                    task = "pixtral_s2b"
                elif llama_s3_pending[0]:
                    llama_s3_pending[0] = False
                    task = "llama_s3"
            if task is None:
                break
            if task == "llama_s2":
                log(f"[{sess}] Work-stealing LLaMA-3.2 Shard 2 [22500:29000] on {sess}...")
                execute_shard_on_vm(sess, "llama32", 22500, 29000, LLAMA_S2, hf_token, batch_size_override=0)
            elif task == "pixtral_s2a":
                log(f"[{sess}] Work-stealing Pixtral-12B Shard 2A [25500:28885] on {sess}...")
                execute_shard_on_vm(sess, "pixtral", 25500, 28885, PIXTRAL_S2A, hf_token, batch_size_override=0)
            elif task == "pixtral_s2b":
                log(f"[{sess}] Work-stealing Pixtral-12B Shard 2B [28885:32269] on {sess}...")
                execute_shard_on_vm(sess, "pixtral", 28885, 32269, PIXTRAL_S2B, hf_token, batch_size_override=0)
            elif task == "llama_s3":
                _, ok_s3 = count_strict_rows(LLAMA_S3_LOCAL, strict_resume_mode=False)
                if ok_s3 < (32269 - 29000):
                    if os.path.exists(LLAMA_S3_LOCAL):
                        try:
                            pd.read_csv(LLAMA_S3_LOCAL).to_csv(LLAMA_S3_COLAB, index=False)
                        except Exception:
                            pass
                    log(f"[{sess}] Local V100 at {ok_s3}/3269 on llama32 tail; finishing remaining rows on {sess}...")
                    execute_shard_on_vm(sess, "llama32", 29000, 32269, LLAMA_S3_COLAB, hf_token, batch_size_override=0)
                with open(LLAMA_FULL_DONE_FLAG, "w") as df_f:
                    df_f.write("done\n")

    def run_g4_qwen():
        sess = "g4-pixtral"
        try:
            stage_vm_environment(sess, is_warm_reuse=g4_qwen_warm)
            execute_shard_on_vm(sess, "qwen3", 0, 32269, QWEN_FINAL, hf_token, batch_size_override=0)
            drain_shared_work(sess)
        finally:
            stop_session_safe(sess)

    def run_g4_llama():
        sess = "g4-llama32"
        try:
            stage_vm_environment(sess, is_warm_reuse=g4_llama_warm)
            execute_shard_on_vm(sess, "llama32", 0, 22500, LLAMA_S1, hf_token, batch_size_override=0)
            drain_shared_work(sess)
        finally:
            stop_session_safe(sess)

    def run_g4_pixtral():
        sess = "g4-pixtral2"
        try:
            stage_vm_environment(sess, is_warm_reuse=g4_pix_warm)
            execute_shard_on_vm(sess, "pixtral", 0, 25500, PIXTRAL_S1, hf_token, batch_size_override=0)
            drain_shared_work(sess)
        finally:
            stop_session_safe(sess)

    workers = []
    if need_qwen_vm:
        workers.append(("g4_qwen3", run_g4_qwen))
    if need_llama_vm:
        workers.append(("g4_llama32", run_g4_llama))
    if need_pix_vm:
        workers.append(("g4_pixtral", run_g4_pixtral))

    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(fn): name for name, fn in workers}
        errors = []
        for fut in as_completed(futs):
            wname = futs[fut]
            try:
                fut.result()
            except Exception as e:
                log(f"[ERROR:{wname}] {e}")
                errors.append((wname, str(e)))

    rem_s = run_colab_admin(["sessions"])
    bal_s = run_colab_admin(["usage"])
    log(f"Post-run sessions:\n{(rem_s.stdout + rem_s.stderr).strip()}")
    log(f"Post-run usage:\n{(bal_s.stdout + bal_s.stderr).strip()}")

    if errors:
        raise RuntimeError(f"One or more extraction jobs failed: {errors}")

    merge_and_certify_full_csv(manifest_df, [LLAMA_S1, LLAMA_S2, LLAMA_S3_LOCAL, LLAMA_S3_COLAB], LLAMA_FINAL, "LLaMA-3.2-11B")
    with open(LLAMA_FULL_DONE_FLAG, "w") as df_f:
        df_f.write("done\n")
    merge_and_certify_full_csv(manifest_df, [PIXTRAL_S1, PIXTRAL_S2A, PIXTRAL_S2B], PIXTRAL_FINAL, "Pixtral-12B")

    tot_q, ok_q = count_strict_rows(QWEN_FINAL, strict_resume_mode=False)
    if tot_q != EXPECTED_ROWS or ok_q != EXPECTED_ROWS:
        raise RuntimeError(f"Qwen3 final audit failed: rows={tot_q}, strict_ok={ok_q}")

    voted_csv = os.path.join(OUT_DIR, "evalmi_train_32k_prompted_ClauseVote_Quorum.csv")
    stats_json = os.path.join(OUT_DIR, "evalmi_train_32k_prompted_quorum_stats.json")
    log("All 3 full-resolution orthogonal 32,269-row CSVs certified at 100.000% strict regex! Synthesizing ClauseVote >= 2/3 Quorum...")
    subprocess.run(
        [
            sys.executable,
            MERGER_SCRIPT,
            "--qwen_csv", QWEN_FINAL,
            "--llama_csv", LLAMA_FINAL,
            "--pixtral_csv", PIXTRAL_FINAL,
            "--out_csv", voted_csv,
            "--stats_json", stats_json,
        ],
        check=True,
    )
    log(f"ALL DONE! Final 3-family voted CSV: {voted_csv}")


if __name__ == "__main__":
    main()
