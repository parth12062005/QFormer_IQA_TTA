#!/usr/bin/env python3
"""
High-Speed Double-Buffered `hf_xet` Streaming Extractor for MizzenAI/HPDv3
(images.tar.gz.00 .. images.tar.gz.12 -> ~129.57 GiB).

Uses `huggingface_hub.hf_hub_download` (backed by Rust multi-threaded `hf_xet` at 250-500 MB/s)
with 1-shard-ahead background prefetching, piping each 10 GiB shard sequentially into a single
continuous `tar -xzf - -C /home/ovais/QFormer_IQA_TTA/dataset/HPDv3` process and immediately
deleting each shard file + `.cache` metadata once piped.
  - Peak temporary shard storage at any moment: <= 20 GiB (out of ~281 GiB free).
  - Final `.tar.gz` storage on disk: 0.00 GiB.
"""
import os
import sys
import time
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download

REPO_ID = "MizzenAI/HPDv3"
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3"
STAGE_DIR = os.path.join(OUT_DIR, "_shard_staging")
SHARD_NAMES = [f"images.tar.gz.{i:02d}" for i in range(13)]
PIPE_BUF_BYTES = 16 * 1024 * 1024  # 16 MiB disk->pipe chunks
MIN_FREE_GIB = 25.0


def fetch_shard(fname: str) -> str:
    s_dir = os.path.join(STAGE_DIR, fname + "_dir")
    os.makedirs(s_dir, exist_ok=True)
    for attempt in range(1, 6):
        try:
            local_path = hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=fname,
                local_dir=s_dir,
            )
            return local_path
        except Exception as err:
            if attempt == 5:
                raise
            wait_s = min(2 ** attempt, 20)
            print(f"  [WARN] hf_hub_download retry #{attempt} on {fname} ({err}); waiting {wait_s}s...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Unreachable on {fname}")


def cleanup_shard_dir(fname: str):
    s_dir = os.path.join(STAGE_DIR, fname + "_dir")
    shutil.rmtree(s_dir, ignore_errors=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    shutil.rmtree(STAGE_DIR, ignore_errors=True)
    os.makedirs(STAGE_DIR, exist_ok=True)

    free0 = shutil.disk_usage(OUT_DIR).free / (1024 ** 3)
    print(f"[Init] Starting hf_xet double-buffered HPDv3 extraction -> {OUT_DIR} | Free Disk: {free0:.2f} GiB", flush=True)

    tar_cmd = ["tar", "-xzf", "-", "--skip-old-files", "-C", OUT_DIR]
    tar_proc = subprocess.Popen(tar_cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    total_piped = 0

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            # Submit shard 00 immediately
            next_future = pool.submit(fetch_shard, SHARD_NAMES[0])

            for idx, fname in enumerate(SHARD_NAMES):
                dl_t0 = time.time()
                print(f"\n[Shard {idx:02d}/12] Waiting for hf_xet download of {fname}...", flush=True)
                shard_path = next_future.result()
                dl_dt = time.time() - dl_t0
                sz_bytes = os.path.getsize(shard_path)

                # Check disk headroom before prefetching next 10 GiB shard
                free_gib = shutil.disk_usage(OUT_DIR).free / (1024 ** 3)
                if free_gib < MIN_FREE_GIB:
                    raise RuntimeError(f"SAFETY STOP: Free disk {free_gib:.2f} GiB < {MIN_FREE_GIB} GiB!")

                # Prefetch shard idx+1 in background while piping shard idx into tar -xzf -
                if idx + 1 < len(SHARD_NAMES):
                    next_future = pool.submit(fetch_shard, SHARD_NAMES[idx + 1])

                pipe_t0 = time.time()
                print(
                    f"[Shard {idx:02d}/12] Downloaded {fname} ({sz_bytes/(1024**3):.2f} GiB, wait={dl_dt:.1f}s) | "
                    f"Piping to tar -xzf - (Disk Free: {free_gib:.1f} GiB)...",
                    flush=True,
                )

                with open(shard_path, "rb") as sf:
                    while True:
                        buf = sf.read(PIPE_BUF_BYTES)
                        if not buf:
                            break
                        if tar_proc.poll() is not None:
                            raise RuntimeError(f"tar exited early with code {tar_proc.returncode}")
                        tar_proc.stdin.write(buf)
                        total_piped += len(buf)

                pipe_dt = time.time() - pipe_t0
                cleanup_shard_dir(fname)
                free_after = shutil.disk_usage(OUT_DIR).free / (1024 ** 3)
                elapsed = max(time.time() - t0, 1e-3)
                eff_mbs = (total_piped / (1024 ** 2)) / elapsed
                print(
                    f"[Shard {idx:02d}/12 DONE] Extracted & removed temp {fname} (pipe={pipe_dt:.1f}s) | "
                    f"Cumulative: {total_piped/(1024**3):.2f}/129.57 GiB | Avg {eff_mbs:.1f} MiB/s | Disk Free: {free_after:.1f} GiB",
                    flush=True,
                )

        tar_proc.stdin.close()
        ret = tar_proc.wait()
        shutil.rmtree(STAGE_DIR, ignore_errors=True)
        if ret != 0:
            raise RuntimeError(f"tar exited with code {ret}")

        tot_min = (time.time() - t0) / 60.0
        free_end = shutil.disk_usage(OUT_DIR).free / (1024 ** 3)
        print(
            f"\n[SUCCESS] Extracted all 13 HPDv3 shards ({total_piped/(1024**3):.2f} GiB) in {tot_min:.2f} min! "
            f"Final Disk Free: {free_end:.2f} GiB",
            flush=True,
        )

    except Exception as exc:
        print(f"\n[ERROR] Extraction failed: {exc}", flush=True)
        try:
            if tar_proc.stdin and not tar_proc.stdin.closed:
                tar_proc.stdin.close()
            tar_proc.terminate()
        except Exception:
            pass
        shutil.rmtree(STAGE_DIR, ignore_errors=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
