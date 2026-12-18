#!/usr/bin/env python3
import subprocess

COLAB_BIN = "/home/ovais/.local/bin/colab"

for cmd in (["sessions"], ["usage"]):
    r = subprocess.run([COLAB_BIN] + cmd, capture_output=True, text=True, timeout=30)
    print(f"=== colab {' '.join(cmd)} ===")
    s_out = (r.stdout + r.stderr).strip()
    print(s_out)
    if cmd == ["sessions"]:
        sess_out = s_out

for sess in ("g4-llama32", "g4-pixtral", "g4-pixtral2"):
    if sess in sess_out:
        print(f"\n=== {sess} ===")
        code = (
            "import subprocess, glob\n"
            "print('GPU:', subprocess.getoutput('nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'))\n"
            "for lg in sorted(glob.glob('/content/worker_*.log'))[-2:]:\n"
            "    print('LOG:', lg)\n"
            "    print(subprocess.getoutput('tail -n 4 ' + lg))\n"
        )
        r = subprocess.run([COLAB_BIN, "exec", "-s", sess, "--timeout", "20"], input=code, capture_output=True, text=True, timeout=30)
        print((r.stdout + r.stderr).strip())
