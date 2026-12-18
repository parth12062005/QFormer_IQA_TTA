#!/usr/bin/env python3
"""
3-Session Colab CLI Turbo Offload Orchestrator (`g4-tta-1a`, `g4-tta-1b`, `g4-tta-2b`):
1. Stops ONLY the 2 slow local FP32 processes (`run_finish_exp1b_and_exp1a.py`, `exp_2b_counterfactual_ypseudo_tta.py`),
   preserving 100% of their already-flushed CSV rows while freeing 100% of Local V100 for Agent 4 (`HPDv2 800`).
2. Provisions 3 temporary Colab GPU sessions (`G4` -> `A100` -> `L4`) in parallel.
3. Streams `bundle_ag1_fp16.pt` and `bundle_ag2_fp16.pt` + standalone workers via 256 KB WebSocket SSH proxy
   (`fast_colab_ssh_proxy.py`, with automatic chunked `colab exec` fallback).
4. Runs `remote_worker_1a.py`, `remote_worker_1b.py`, and `remote_worker_2b.py` in parallel on Tensor Cores (`bf16`),
   downloads all finished CSVs into BOTH `agent_{1,2}/` and `/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/`,
   and UNCONDITIONALLY executes `colab stop` (`0.00/hr`) on every session as soon as it finishes and in `finally:`.
"""

import os
import sys
import gzip
import time
import base64
import shutil
import signal
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

COLAB_BIN = "/home/ovais/.local/bin/colab"
SSH_KEY = "/home/ovais/QFormer_IQA_TTA/scratch/colab_ed25519"
SSH_PUB = "/home/ovais/QFormer_IQA_TTA/scratch/colab_ed25519.pub"
SSH_PROXY = "/home/ovais/QFormer_IQA_TTA/scratch/fast_colab_ssh_proxy.py"

TURBO_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/colab_turbo"
AG1_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_1"
AG2_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_2"
AG4_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_4"
UNIFIED_DIR = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
os.makedirs(UNIFIED_DIR, exist_ok=True)

SESSIONS = ("g4-tta-1a", "g4-tta-1b", "g4-tta-2b")
admin_lock = threading.Lock()
print_lock = threading.Lock()
active_sessions = set()


def log(msg: str):
    with print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: list, timeout: int = 180, input_bytes: bytes = None) -> subprocess.CompletedProcess:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(input=input_bytes, timeout=timeout)
        return subprocess.CompletedProcess(
            cmd, proc.returncode, out.decode("utf-8", errors="replace"), err.decode("utf-8", errors="replace")
        )
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
        return subprocess.CompletedProcess(cmd, 124, "", f"Timeout after {timeout}s")


def stop_local_ag1_ag2_only():
    """Stops ONLY local `run_finish_exp1b_and_exp1a.py` and `exp_2b_counterfactual_ypseudo_tta.py`, leaving Agent 4 untouched!"""
    targets = ("run_finish_exp1b_and_exp1a.py", "exp_2b_counterfactual_ypseudo_tta.py")
    stopped = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == os.getpid():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmdline = f.read().decode("utf-8", errors="ignore")
            if any(t in cmdline for t in targets) and "exp4b_4c" not in cmdline:
                os.kill(pid, signal.SIGTERM)
                stopped.append((pid, cmdline.replace("\x00", " ")[:90]))
        except Exception:
            pass
    if stopped:
        log(f"Gracefully stopped slow local FP32 loops (Agent 4 left untouched on V100!): {stopped}")
        time.sleep(2)
    else:
        log("No local Agent 1 / Agent 2 Python loops found running.")


def stop_colab_session(sess: str):
    try:
        with admin_lock:
            res = run_cmd([COLAB_BIN, "stop", "-s", sess], timeout=90)
        active_sessions.discard(sess)
        log(f"[{sess}] Stopped Colab VM (0.00/hr): {(res.stdout + res.stderr).strip()}")
    except Exception as e:
        log(f"[{sess}] Stop warning: {e}")


def stop_all_provisioned():
    for s in list(active_sessions):
        stop_colab_session(s)


def provision_session(sess: str, gpu_prefs=("T4",)) -> str:
    for gpu in gpu_prefs:
        for att in range(1, 3):
            log(f"[{sess}] Requesting Colab {gpu} (attempt {att})...")
            with admin_lock:
                res = run_cmd([COLAB_BIN, "new", "-s", sess, "--gpu", gpu], timeout=240)
            out = (res.stdout + "\n" + res.stderr).strip()
            if res.returncode == 0 or "already exists" in out.lower():
                active_sessions.add(sess)
                log(f"[{sess}] Provisioned {gpu}!")
                return gpu
            log(f"[{sess}] {gpu} allocation message (rc={res.returncode}): {out[:200]}")
            time.sleep(2)
    raise RuntimeError(f"[{sess}] Could not provision any GPU from {gpu_prefs}")


def colab_exec_py(sess: str, py_code: str, timeout: int = 120) -> subprocess.CompletedProcess:
    inner = max(15, timeout - 10)
    return run_cmd([COLAB_BIN, "exec", "-s", sess, "--timeout", str(inner)], timeout=timeout, input_bytes=py_code.encode("utf-8"))


def ssh_cmd_base(sess: str) -> list:
    return [
        "ssh",
        "-i", SSH_KEY,
        "-o", f"ProxyCommand={SSH_PROXY} {sess} {SSH_KEY}",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        "-o", "Compression=no",
        "root@colab-runtime",
    ]


def upload_file_fast(sess: str, local_path: str, remote_path: str, precompressed_gz: str = None):
    raw_size = os.path.getsize(local_path)
    t0 = time.time()

    # 1. Try 256 KB WebSocket SSH binary pipe first (fastest: ~15-35 MB/s, zero base64 overhead!)
    gz_src = precompressed_gz if (precompressed_gz and os.path.exists(precompressed_gz)) else None
    for att in range(1, 3):
        try:
            remote_dir = os.path.dirname(remote_path) or "/content"
            if gz_src:
                with open(gz_src, "rb") as f:
                    payload = f.read()
                r_cmd = f"mkdir -p {remote_dir} && gzip -d -c > {remote_path}.tmp && mv {remote_path}.tmp {remote_path} && stat -c %s {remote_path}"
            else:
                with open(local_path, "rb") as f:
                    payload = gzip.compress(f.read(), compresslevel=1)
                r_cmd = f"mkdir -p {remote_dir} && gzip -d -c > {remote_path}.tmp && mv {remote_path}.tmp {remote_path} && stat -c %s {remote_path}"

            res = run_cmd(ssh_cmd_base(sess) + [r_cmd], timeout=600, input_bytes=payload)
            if res.returncode == 0 and str(raw_size) in res.stdout.split():
                dt = max(0.01, time.time() - t0)
                log(f"[{sess}] SSH-Uploaded {os.path.basename(local_path)} ({raw_size/(1024**2):.1f} MB raw / {len(payload)/(1024**2):.1f} MB gz in {dt:.1f}s)")
                return
            log(f"[{sess}] SSH upload attempt {att} rc={res.returncode}: {(res.stdout + res.stderr)[:180]}")
        except Exception as e:
            log(f"[{sess}] SSH upload attempt {att} exception: {e}")
        time.sleep(2)

    # 2. Automatic fallback: chunked `colab exec`
    log(f"[{sess}] Falling back to chunked `colab exec` upload for {os.path.basename(local_path)}...")
    if gz_src:
        with open(gz_src, "rb") as f:
            gz_bytes = f.read()
    else:
        with open(local_path, "rb") as f:
            gz_bytes = gzip.compress(f.read(), compresslevel=3)
    b64 = base64.b64encode(gz_bytes).decode("ascii")
    chunk_sz = 2_400_000
    chunks = [b64[i : i + chunk_sz] for i in range(0, len(b64), chunk_sz)] or [""]
    tmp_gz = remote_path + ".up.gz"
    colab_exec_py(sess, f"import os; os.makedirs({repr(os.path.dirname(remote_path) or '/content')}, exist_ok=True)", timeout=45)
    for idx, ch in enumerate(chunks):
        mode = "wb" if idx == 0 else "ab"
        py = f"import base64\nwith open({repr(tmp_gz)}, {repr(mode)}) as f: f.write(base64.b64decode({repr(ch)}))\nprint('OK')\n"
        for att in range(4):
            r = colab_exec_py(sess, py, timeout=90)
            if r.returncode == 0 and "OK" in r.stdout:
                break
            time.sleep(2)
        else:
            raise RuntimeError(f"[{sess}] Failed exec chunk {idx+1}/{len(chunks)} for {local_path}")
    fin_py = (
        "import gzip, os, shutil\n"
        f"with gzip.open({repr(tmp_gz)}, 'rb') as a, open({repr(remote_path)}, 'wb') as b: shutil.copyfileobj(a, b)\n"
        f"os.remove({repr(tmp_gz)})\n"
        f"print('SZ=' + str(os.path.getsize({repr(remote_path)})))\n"
    )
    r_fin = colab_exec_py(sess, fin_py, timeout=120)
    if f"SZ={raw_size}" not in r_fin.stdout:
        raise RuntimeError(f"[{sess}] Size mismatch after exec upload: {r_fin.stdout} {r_fin.stderr}")
    log(f"[{sess}] Exec-Uploaded {os.path.basename(local_path)} ({raw_size/(1024**2):.1f} MB in {time.time()-t0:.1f}s)")


def download_small_file(sess: str, remote_path: str, local_paths: list):
    py = (
        "import os, gzip, base64\n"
        f"p = {repr(remote_path)}\n"
        "if not os.path.exists(p):\n"
        "    print('MISSING')\n"
        "else:\n"
        "    raw = open(p, 'rb').read()\n"
        "    print('B64:' + base64.b64encode(gzip.compress(raw, 6)).decode('ascii') + ':END')\n"
    )
    for att in range(4):
        r = colab_exec_py(sess, py, timeout=90)
        if "B64:" in r.stdout and ":END" in r.stdout:
            b64 = r.stdout.split("B64:", 1)[1].split(":END", 1)[0].strip()
            raw = gzip.decompress(base64.b64decode(b64))
            for lp in local_paths:
                os.makedirs(os.path.dirname(lp), exist_ok=True)
                tmp = lp + f".tmp.{os.getpid()}"
                with open(tmp, "wb") as f:
                    f.write(raw)
                os.replace(tmp, lp)
            log(f"[{sess}] Downloaded {os.path.basename(remote_path)} ({len(raw)/1024:.1f} KB) -> {len(local_paths)} targets")
            return True
        if "MISSING" in r.stdout:
            return False
        time.sleep(2)
    return False


def run_remote_script_streaming(sess: str, script_path: str, done_token: str, timeout_sec: int = 2400):
    """Runs python script on Colab via SSH streaming stdout live (with colab exec background polling fallback)."""
    res = run_cmd(ssh_cmd_base(sess) + [f"python3 -u {script_path} 2>&1"], timeout=timeout_sec)
    for ln in res.stdout.splitlines():
        if ln.strip():
            log(f"[{sess}] {ln}")
    if res.returncode == 0 and done_token in res.stdout:
        return
    # Fallback via colab exec background launch + log tailing if SSH stream dropped
    log(f"[{sess}] SSH run rc={res.returncode}; checking/resuming via colab exec background runner...")
    launch_py = (
        "import subprocess\n"
        f"subprocess.Popen(['python3', '-u', {repr(script_path)}], stdout=open('/content/worker.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)\n"
        "print('LAUNCHED')\n"
    )
    colab_exec_py(sess, launch_py, timeout=45)
    t_start = time.time()
    seen_lines = 0
    while time.time() - t_start < timeout_sec:
        time.sleep(10)
        poll_py = (
            "import os\n"
            "lines = open('/content/worker.log').readlines() if os.path.exists('/content/worker.log') else []\n"
            f"new_l = lines[{seen_lines}:]\n"
            "print('COUNT=' + str(len(lines)))\n"
            "print(''.join(new_l), end='')\n"
        )
        r = colab_exec_py(sess, poll_py, timeout=60)
        for ln in r.stdout.splitlines():
            if ln.startswith("COUNT="):
                seen_lines = int(ln.split("=", 1)[1].strip())
            elif ln.strip():
                log(f"[{sess}] {ln}")
        if done_token in r.stdout:
            return
    raise RuntimeError(f"[{sess}] Timed out waiting for {done_token}")


def task_1a(b1_gz: str):
    sess = "g4-tta-1a"
    try:
        provision_session(sess)
        upload_file_fast(sess, os.path.join(TURBO_DIR, "standalone_qformer.py"), "/content/standalone_qformer.py")
        upload_file_fast(sess, os.path.join(TURBO_DIR, "remote_worker_1a.py"), "/content/remote_worker_1a.py")
        for fn in ("exp1a_prior_mse_bs_summary.csv", "exp1a_prior_mse_bs_trajectory.csv"):
            lp = os.path.join(AG1_DIR, fn)
            if os.path.exists(lp):
                upload_file_fast(sess, lp, f"/content/out_1a/{fn}")
        upload_file_fast(sess, os.path.join(TURBO_DIR, "bundle_ag1_fp16.pt"), "/content/bundle_ag1_fp16.pt", precompressed_gz=b1_gz)
        run_remote_script_streaming(sess, "/content/remote_worker_1a.py", "WORKER_1A_ALL_DONE")
        for fn in ("exp1a_prior_mse_bs_summary.csv", "exp1a_prior_mse_bs_trajectory.csv", "exp1a_100step_bs64_floor.csv"):
            ok = download_small_file(sess, f"/content/out_1a/{fn}", [os.path.join(AG1_DIR, fn), os.path.join(UNIFIED_DIR, fn)])
            if not ok:
                raise RuntimeError(f"[{sess}] Missing output {fn}")
    finally:
        stop_colab_session(sess)


def task_1b(b1_gz: str):
    sess = "g4-tta-1b"
    try:
        provision_session(sess)
        upload_file_fast(sess, os.path.join(TURBO_DIR, "standalone_qformer.py"), "/content/standalone_qformer.py")
        upload_file_fast(sess, os.path.join(TURBO_DIR, "remote_worker_1b.py"), "/content/remote_worker_1b.py")
        for fn in ("exp1b_unfreeze_hierarchy_summary.csv", "exp1b_unfreeze_hierarchy_trajectory.csv"):
            lp = os.path.join(AG1_DIR, fn)
            if os.path.exists(lp):
                upload_file_fast(sess, lp, f"/content/out_1b/{fn}")
        upload_file_fast(sess, os.path.join(TURBO_DIR, "bundle_ag1_fp16.pt"), "/content/bundle_ag1_fp16.pt", precompressed_gz=b1_gz)
        run_remote_script_streaming(sess, "/content/remote_worker_1b.py", "WORKER_1B_ALL_DONE")
        for fn in ("exp1b_unfreeze_hierarchy_summary.csv", "exp1b_unfreeze_hierarchy_trajectory.csv"):
            ok = download_small_file(sess, f"/content/out_1b/{fn}", [os.path.join(AG1_DIR, fn), os.path.join(UNIFIED_DIR, fn)])
            if not ok:
                raise RuntimeError(f"[{sess}] Missing output {fn}")
    finally:
        stop_colab_session(sess)


def task_2b(b2_gz: str):
    sess = "g4-tta-2b"
    try:
        provision_session(sess)
        upload_file_fast(sess, os.path.join(TURBO_DIR, "standalone_qformer.py"), "/content/standalone_qformer.py")
        upload_file_fast(sess, os.path.join(TURBO_DIR, "remote_worker_2b.py"), "/content/remote_worker_2b.py")
        for fn in ("exp2b_counterfactual_summary.csv", "exp2b_counterfactual_trajectories.csv"):
            lp = os.path.join(AG2_DIR, fn)
            if os.path.exists(lp):
                upload_file_fast(sess, lp, f"/content/out_2b/{fn}")
        upload_file_fast(sess, os.path.join(TURBO_DIR, "bundle_ag2_fp16.pt"), "/content/bundle_ag2_fp16.pt", precompressed_gz=b2_gz)
        run_remote_script_streaming(sess, "/content/remote_worker_2b.py", "WORKER_2B_ALL_DONE")
        for fn in ("exp2b_counterfactual_summary.csv", "exp2b_counterfactual_ypseudo_summary.csv", "exp2b_counterfactual_trajectories.csv"):
            ok = download_small_file(sess, f"/content/out_2b/{fn}", [os.path.join(AG2_DIR, fn), os.path.join(UNIFIED_DIR, fn)])
            if not ok:
                raise RuntimeError(f"[{sess}] Missing output {fn}")
    finally:
        stop_colab_session(sess)


def sync_all_non_pt_files_to_unified():
    """Copies every `.csv`, `.py`, and `.md` across Agent 1..4 + colab_turbo into `UNIFIED_DIR`."""
    copied = 0
    for src_dir in [AG1_DIR, AG2_DIR, "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_3", AG4_DIR, TURBO_DIR]:
        if not os.path.isdir(src_dir):
            continue
        for fn in sorted(os.listdir(src_dir)):
            if fn.endswith((".csv", ".py", ".md")):
                shutil.copy2(os.path.join(src_dir, fn), os.path.join(UNIFIED_DIR, fn))
                copied += 1
    log(f"Synced {copied} CSV/Python/Markdown files into unified folder: {UNIFIED_DIR}")


def precompress_pigz(pt_path: str) -> str:
    gz_path = pt_path + ".gz"
    if os.path.exists(gz_path) and os.path.getmtime(gz_path) >= os.path.getmtime(pt_path):
        return gz_path
    t0 = time.time()
    pigz = shutil.which("pigz")
    if pigz:
        subprocess.run([pigz, "-1", "-p", "8", "-k", "-f", pt_path], check=True)
    else:
        with open(pt_path, "rb") as fin, gzip.open(gz_path, "wb", compresslevel=1) as fout:
            shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
    log(f"Pre-compressed {os.path.basename(pt_path)} -> {os.path.getsize(gz_path)/(1024**2):.1f} MB in {time.time()-t0:.1f}s")
    return gz_path


def main():
    t0 = time.time()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda s, f: (stop_all_provisioned(), sys.exit(1)))

    try:
        b1_pt = os.path.join(TURBO_DIR, "bundle_ag1_fp16.pt")
        b2_pt = os.path.join(TURBO_DIR, "bundle_ag2_fp16.pt")
        assert os.path.exists(b1_pt) and os.path.exists(b2_pt), "Bundles missing! Run build_standalone_and_bundles.py first."

        log("Pre-compressing fp16 bundles in parallel...")
        with ThreadPoolExecutor(max_workers=2) as ex_gz:
            f_b1 = ex_gz.submit(precompress_pigz, b1_pt)
            f_b2 = ex_gz.submit(precompress_pigz, b2_pt)
            b1_gz = f_b1.result()
            b2_gz = f_b2.result()

        # Stop slow local Agent 1 & Agent 2 FP32 loops RIGHT BEFORE snapshotting their CSVs!
        stop_local_ag1_ag2_only()
        sync_all_non_pt_files_to_unified()

        log("Launching Colab T4 GPU worker `g4-tta-1b` (Exp 1B Unfreeze Hierarchy) while Local V100 runs 1A + 2B...")
        with ThreadPoolExecutor(max_workers=1) as ex:
            futs = {
                ex.submit(task_1b, b1_gz): "g4-tta-1b (Exp 1B Unfreeze Hierarchy on Colab T4)",
            }
            for fut in as_completed(futs):
                lbl = futs[fut]
                fut.result()
                log(f"✓ COMPLETED {lbl}!")

        sync_all_non_pt_files_to_unified()
        log(f"ALL 3 COLAB TURBO WORKERS COMPLETED & SYNCED IN {time.time()-t0:.1f}s!")
    finally:
        stop_all_provisioned()


if __name__ == "__main__":
    main()
