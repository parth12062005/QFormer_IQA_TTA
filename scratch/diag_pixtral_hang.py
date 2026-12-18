#!/usr/bin/env python3
import subprocess

COLAB_BIN = "/home/ovais/.local/bin/colab"

code = """
import subprocess, glob, os
print("GPU:", subprocess.getoutput("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"))
print("PROCS:", subprocess.getoutput("ps -eo pid,ppid,pcpu,etime,stat,cmd | grep colab_remote_zero_cot_worker | grep -v grep"))
for p in sorted(glob.glob("/content/*.progress.json")):
    print("PROG", p, open(p).read().strip())
for lg in sorted(glob.glob("/content/worker_pixtral_*.log")):
    print("TAIL", lg)
    print(subprocess.getoutput(f"tail -n 15 {lg}"))
"""

for sess in ("g4-pixtral", "g4-pixtral2"):
    print(f"================ {sess} ================")
    r = subprocess.run([COLAB_BIN, "exec", "-s", sess, "--timeout", "30"], input=code, capture_output=True, text=True, timeout=40)
    print((r.stdout + r.stderr).strip())
