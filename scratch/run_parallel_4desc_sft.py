#!/usr/bin/env python3
"""
Parallel Dual-GPU Orchestrator for Cue-to-4-Aspect SFT Description Synthesis:
  - Worker A (Local 32 GB Tesla V100, idle):
      1. SynArtifact full [0:1310] -> `synartifact_4desc_sft.csv` (1,310 rows)
      2. HADM Part B [27000:37554] -> `hadm_4desc_partB.csv` (10,554 rows)
  - Worker B (Temporary Colab `g4-synth` GPU — G4 / A100 / L4, isolated from active `g4-llama32`, `g4-pixtral`, `g4-pixtral2`):
      1. HADM Part A [0:27000]     -> `hadm_4desc_partA.csv` (27,000 rows)
      2. Immediately terminates `g4-synth` (`colab stop -s g4-synth`) in `finally:` upon download!
  - Final Merger & Strict Validator:
      Merges Part A + Part B in exact `hadm_raw_manifest.csv` row order -> `hadm_4desc_sft.csv` (37,554 rows),
      verifies 100.000% row parity, 100.000% strict 4-line regex, and 0 bbox leaks on both final CSVs,
      while preserving `synartifact_fig2_sft.csv` and `hadm_fig2_sft.csv` untouched.
"""

import os
import sys
import csv
import gzip
import time
import base64
import threading
import subprocess

COLAB_BIN = "/home/ovais/.local/bin/colab"
PYTHON_LOCAL = "/home/ovais/miniconda/envs/qwen_vl/bin/python"
SESSION = "g4-synth"
HF_TOKEN_FILE = "/home/ovais/.cache/huggingface/token"

LOCAL_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/mllm_sft_descriptions"
WORKER_SCRIPT = "/home/ovais/QFormer_IQA_TTA/scratch/synth_4desc_sft_worker.py"

SYN_IN = os.path.join(LOCAL_DIR, "synartifact_raw_manifest.csv")
HADM_IN = os.path.join(LOCAL_DIR, "hadm_raw_manifest.csv")

SYN_OUT = os.path.join(LOCAL_DIR, "synartifact_4desc_sft.csv")
HADM_PART_A = os.path.join(LOCAL_DIR, "hadm_4desc_partA.csv")
HADM_PART_B = os.path.join(LOCAL_DIR, "hadm_4desc_partB.csv")
HADM_OUT = os.path.join(LOCAL_DIR, "hadm_4desc_sft.csv")

SPLIT_IDX = 27000
PRINT_LOCK = threading.Lock()


def log(tag: str, msg: str):
    with PRINT_LOCK:
        print(f"[{time.strftime('%H:%M:%S')}] [{tag}] {msg}", flush=True)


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


def colab_exec(py_code: str, timeout: int = 85) -> subprocess.CompletedProcess:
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
            r = colab_exec(py, timeout=80)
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
    r = colab_exec(fin, timeout=80)
    if f"SIZE={len(raw)}" not in (r.stdout or ""):
        raise RuntimeError(f"Size mismatch uploading {local_path}: {r.stdout} {r.stderr}")
    log("Colab-Synth", f"Uploaded {os.path.basename(local_path)} ({len(raw)/1024:.1f} KB -> {len(gz)/1024:.1f} KB gz)")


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
    r = colab_exec(prep, timeout=85)
    out = r.stdout or ""
    if "MISSING" in out or "GZ=" not in out:
        return False
    gz_sz = int(out.split("GZ=")[1].splitlines()[0].strip())
    log("Colab-Synth", f"Downloading compressed {os.path.basename(local_path)} ({gz_sz/(1024*1024):.2f} MB gz)...")
    buf = bytearray()
    off = 0
    while off < gz_sz:
        py = (
            "import base64\n"
            f"with open({repr(remote_gz)}, 'rb') as f:\n"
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
            time.sleep(2)
        else:
            return False
        if not chunk:
            break
        buf.extend(chunk)
        off += len(chunk)
    colab_exec(f"import os\nif os.path.exists({repr(remote_gz)}): os.remove({repr(remote_gz)})\n", timeout=35)
    raw = gzip.decompress(bytes(buf))
    tmp_l = local_path + ".tmp"
    with open(tmp_l, "wb") as f:
        f.write(raw)
    os.replace(tmp_l, local_path)
    log("Colab-Synth", f"Saved {local_path} ({len(raw)/(1024*1024):.2f} MB raw)")
    return True


def provision_synth_session() -> bool:
    chk = run_cmd([COLAB_BIN, "sessions"], timeout=90)
    if SESSION in (chk.stdout + chk.stderr):
        log("Colab-Synth", f"Reusing existing `{SESSION}` session.")
        return True
    for gpu in ("G4", "A100", "L4", "T4"):
        log("Colab-Synth", f"Requesting temporary Colab {gpu} session `{SESSION}`...")
        res = run_cmd([COLAB_BIN, "new", "-s", SESSION, "--gpu", gpu], timeout=240)
        out = (res.stdout + "\n" + res.stderr).strip()
        if res.returncode == 0:
            log("Colab-Synth", f"Allocated {gpu} for `{SESSION}`!")
            return True
        log("Colab-Synth", f"Could not allocate {gpu}: {out}")
    return False


def stop_synth_session():
    log("Colab-Synth", f"Terminating temporary session `{SESSION}` immediately...")
    r = run_cmd([COLAB_BIN, "stop", "-s", SESSION], timeout=120)
    log("Colab-Synth", f"Stopped `{SESSION}`: {(r.stdout + r.stderr).strip()}")


def run_local_worker_cmd(args_list: list):
    cmd = [PYTHON_LOCAL, "-u", WORKER_SCRIPT] + args_list
    log("Local-V100", "Launching: " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        ln = line.rstrip()
        if ln:
            log("Local-V100", ln)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Local V100 worker exited with code {rc}")


def run_colab_part_a(state: dict):
    if os.path.exists(HADM_PART_A):
        with open(HADM_PART_A, "r", encoding="utf-8") as f:
            cnt = sum(1 for _ in csv.DictReader(f))
        if cnt == SPLIT_IDX:
            log("Colab-Synth", f"HADM Part A already complete ({cnt}/{SPLIT_IDX} rows). Skipping Colab launch.")
            state["part_a_ok"] = True
            return

    if not provision_synth_session():
        log("Colab-Synth", "WARNING: Could not allocate 4th Colab GPU; Local V100 will seamlessly pick up Part A after Part B.")
        state["part_a_ok"] = False
        return

    try:
        colab_exec("import os; os.makedirs('/content/sft_4desc', exist_ok=True); print('DIR_OK')", timeout=60)
        upload_file(WORKER_SCRIPT, "/content/sft_4desc/synth_4desc_sft_worker.py")
        upload_file(HADM_IN, "/content/sft_4desc/hadm_raw_manifest.csv")
        if os.path.exists(HADM_PART_A):
            upload_file(HADM_PART_A, "/content/sft_4desc/hadm_4desc_partA.csv")

        hf_token = open(HF_TOKEN_FILE).read().strip() if os.path.exists(HF_TOKEN_FILE) else ""
        launch_py = f"""
import os, subprocess
if os.path.exists("/content/sft_4desc/worker.done"):
    os.remove("/content/sft_4desc/worker.done")
env = os.environ.copy()
env["HF_TOKEN"] = {repr(hf_token)}
env["PYTHONUNBUFFERED"] = "1"
cmd = [
    "python3", "-u", "/content/sft_4desc/synth_4desc_sft_worker.py",
    "--in_csv", "/content/sft_4desc/hadm_raw_manifest.csv",
    "--out_csv", "/content/sft_4desc/hadm_4desc_partA.csv",
    "--start_idx", "0",
    "--end_idx", "{SPLIT_IDX}",
    "--done_sentinel", "/content/sft_4desc/worker.done",
]
logf = open("/content/sft_4desc/worker.log", "w")
p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
with open("/content/sft_4desc/worker.pid", "w") as pf:
    pf.write(str(p.pid))
print("LAUNCHED_PID=" + str(p.pid))
"""
        r = colab_exec(launch_py, timeout=65)
        log("Colab-Synth", "Remote worker launch: " + (r.stdout + r.stderr).strip())

        log_offset = 0
        while True:
            time.sleep(15)
            poll_py = f"""
import os
pid = int(open('/content/sft_4desc/worker.pid').read().strip())
done = os.path.exists('/content/sft_4desc/worker.done')
alive = False
if os.path.exists(f'/proc/{{pid}}/status'):
    st = open(f'/proc/{{pid}}/status', 'r', errors='ignore').read()
    cmdl = open(f'/proc/{{pid}}/cmdline', 'rb').read() if os.path.exists(f'/proc/{{pid}}/cmdline') else b''
    if ('State:\\tZ' not in st) and len(cmdl) > 0:
        alive = True
data = ''
sz = {log_offset}
if os.path.exists('/content/sft_4desc/worker.log'):
    with open('/content/sft_4desc/worker.log', 'r', errors='ignore') as f:
        f.seek({log_offset})
        data = f.read(65000)
        sz = f.tell()
print(f'ALIVE={{alive}} DONE={{done}} POS={{sz}}')
print('---LOG---')
print(data, end='')
"""
            pr = colab_exec(poll_py, timeout=75)
            out = pr.stdout or ""
            if "ALIVE=" in out and "---LOG---" in out:
                hdr, body = out.split("---LOG---\n", 1) if "---LOG---\n" in out else out.split("---LOG---", 1)
                alive = "ALIVE=True" in hdr
                done = "DONE=True" in hdr
                for tok in hdr.split():
                    if tok.startswith("POS="):
                        log_offset = int(tok.split("=")[1])
                for ln in body.replace("\r", "\n").splitlines():
                    if ln.strip():
                        log("Colab-Synth", ln.strip())
                if done or (not alive):
                    log("Colab-Synth", f"Remote worker exited (done={done}, alive={alive}). Downloading final Part A CSV once...")
                    break

        ok = download_file("/content/sft_4desc/hadm_4desc_partA.csv", HADM_PART_A)
        if ok and os.path.exists(HADM_PART_A):
            with open(HADM_PART_A, "r", encoding="utf-8") as f:
                cnt = sum(1 for _ in csv.DictReader(f))
            log("Colab-Synth", f"Verified downloaded Part A rows: {cnt}/{SPLIT_IDX}")
            state["part_a_ok"] = (cnt == SPLIT_IDX)
        else:
            state["part_a_ok"] = False
    except Exception as e:
        log("Colab-Synth", f"ERROR in Colab Part A worker: {e}")
        state["part_a_ok"] = False
    finally:
        stop_synth_session()


def run_local_v100_jobs(state: dict):
    try:
        run_local_worker_cmd(["--in_csv", SYN_IN, "--out_csv", SYN_OUT])
        run_local_worker_cmd(
            [
                "--in_csv",
                HADM_IN,
                "--out_csv",
                HADM_PART_B,
                "--start_idx",
                str(SPLIT_IDX),
                "--end_idx",
                "-1",
            ]
        )
        state["local_ok"] = True
    except Exception as e:
        log("Local-V100", f"ERROR in Local V100 worker: {e}")
        state["local_ok"] = False


def merge_and_verify():
    from synth_4desc_sft_worker import ASPECTS, BBOX_LEAK_RE, parse_4aspect_text

    # 1. Verify SynArtifact
    with open(SYN_IN, "r", encoding="utf-8") as f:
        syn_raw = list(csv.DictReader(f))
    with open(SYN_OUT, "r", encoding="utf-8") as f:
        syn_out = list(csv.DictReader(f))
    assert len(syn_out) == len(syn_raw), f"SynArtifact count mismatch: {len(syn_out)} vs {len(syn_raw)}"
    for r_in, r_o in zip(syn_raw, syn_out):
        assert r_in["image_id"] == r_o["image_id"]
        ok, _, _ = parse_4aspect_text(r_o["raw_4desc"], hit_max_tokens=False)
        assert ok, f"Invalid 4desc in SynArtifact {r_o['image_id']}"
        assert not BBOX_LEAK_RE.search(r_o["raw_4desc"]), f"BBox leak in SynArtifact {r_o['image_id']}"

    # 2. Merge HADM Part A + Part B -> hadm_4desc_sft.csv
    with open(HADM_IN, "r", encoding="utf-8") as f:
        hadm_raw = list(csv.DictReader(f))
    part_map = {}
    out_fields = None
    for p in (HADM_PART_A, HADM_PART_B):
        with open(p, "r", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            out_fields = rdr.fieldnames
            for r in rdr:
                part_map[r["image_id"]] = r

    assert len(part_map) == len(hadm_raw), f"Merged HADM count mismatch: {len(part_map)} vs {len(hadm_raw)}"

    tmp_m = HADM_OUT + ".tmp"
    with open(tmp_m, "w", newline="", encoding="utf-8") as fout:
        w = csv.DictWriter(fout, fieldnames=out_fields)
        w.writeheader()
        for r_in in hadm_raw:
            iid = r_in["image_id"]
            r_o = part_map[iid]
            ok, _, _ = parse_4aspect_text(r_o["raw_4desc"], hit_max_tokens=False)
            assert ok, f"Invalid 4desc in HADM {iid}"
            assert not BBOX_LEAK_RE.search(r_o["raw_4desc"]), f"BBox leak in HADM {iid}"
            w.writerow(r_o)
    os.replace(tmp_m, HADM_OUT)

    # Clean up part files once merged & certified
    for p in (HADM_PART_A, HADM_PART_B):
        if os.path.exists(p):
            os.remove(p)

    log(
        "AUDIT",
        f"CERTIFIED 100.000% PARITY & STRICT 4-ASPECT REGEX: "
        f"synartifact_4desc_sft.csv ({len(syn_out)}/1310) & hadm_4desc_sft.csv ({len(hadm_raw)}/37554)!",
    )


def main():
    t0 = time.time()
    state = {"part_a_ok": False, "local_ok": False}

    t_local = threading.Thread(target=run_local_v100_jobs, args=(state,), daemon=True)
    t_colab = threading.Thread(target=run_colab_part_a, args=(state,), daemon=True)

    t_local.start()
    t_colab.start()

    t_local.join()
    t_colab.join()

    if not state["local_ok"]:
        log("MAIN", "FATAL: Local V100 worker failed.")
        sys.exit(1)

    if not state["part_a_ok"]:
        log("MAIN", "Completing remaining HADM Part A [0:27000] on Local V100...")
        run_local_worker_cmd(
            [
                "--in_csv",
                HADM_IN,
                "--out_csv",
                HADM_PART_A,
                "--start_idx",
                "0",
                "--end_idx",
                str(SPLIT_IDX),
            ]
        )

    sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
    merge_and_verify()
    log("MAIN", f"ALL DONE in {(time.time() - t0)/60.0:.1f} minutes!")


if __name__ == "__main__":
    main()
