"""Push a built kernel, wait for it, download its outputs to experiments/results/<slug>/.

Usage: python scripts/kaggle_run.py <slug> [--no-push] [--timeout 7200]
Requires KAGGLE_API_TOKEN in env (source scripts/kaggle_env.sh).
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER = os.environ.get("KAGGLE_USERNAME", "your-kaggle-username")  # set KAGGLE_USERNAME


def kg(*args, check=True):
    r = subprocess.run([sys.executable, "-m", "kaggle", *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode != 0:
        raise RuntimeError(out)
    return out


def main():
    slug = sys.argv[1]
    push = "--no-push" not in sys.argv
    timeout = int(sys.argv[sys.argv.index("--timeout") + 1]) if "--timeout" in sys.argv else 7200
    kdir = os.path.join(ROOT, "kaggle", "kernels", slug)
    if push:
        print(kg("kernels", "push", "-p", kdir).strip(), flush=True)
        time.sleep(20)
    t0 = time.time()
    status = ""
    while time.time() - t0 < timeout:
        try:
            status = kg("kernels", "status", f"{USER}/{slug}", check=False).strip()
        except Exception as e:  # transient API errors
            status = str(e)
        s = status.lower()
        if any(k in s for k in ("complete", "error", "cancel")):
            break
        print(f"[{int(time.time() - t0)}s] {status}", flush=True)
        time.sleep(45)
    print("FINAL:", status, flush=True)
    out = os.path.join(ROOT, "experiments", "results", slug)
    os.makedirs(out, exist_ok=True)
    print(kg("kernels", "output", f"{USER}/{slug}", "-p", out, "--force", check=False)[-2000:], flush=True)
    log = [f for f in os.listdir(out) if f.endswith(".log")]
    if log:
        txt = open(os.path.join(out, log[0]), encoding="utf-8", errors="replace").read()
        print("---- log tail ----\n", txt[-4000:])


if __name__ == "__main__":
    main()
