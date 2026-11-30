"""Foreground runner for jobs_ts.jsonl on the Mac (2026-11-27). One train.py process at a time, nice 10, MPS cap 0.14
(~1.65 GiB of ~11.8). Before each start: memory_pressure free >= 25% and swap used <= 5 GB, else stop (no waiting loop).
Skips tags already in out_ts.jsonl or in killed.txt (never relaunch a killed run unchanged). Stops starting new runs after
BUDGET seconds so one shell call stays under 10 minutes. usage: python3 -I run_ts.py [BUDGET]"""
import json, os, re, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 420
OUT = os.path.join(H, "out_ts.jsonl"); KILLED = os.path.join(H, "killed.txt")
done = {json.loads(l)["tag"] for l in open(OUT)} if os.path.exists(OUT) else set()
killed = set(open(KILLED).read().split()) if os.path.exists(KILLED) else set()
def gates():
    free = int(re.search(r"percentage: (\d+)%", subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout).group(1))
    sw = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout
    used = float(re.search(r"used = ([\d.]+)M", sw).group(1))
    return free, used
t0 = time.time()
for l in open(os.path.join(H, "jobs_ts.jsonl")):
    j = json.loads(l)
    if j["tag"] in done or j["tag"] in killed: continue
    if time.time() - t0 > BUDGET: print("budget reached"); break
    free, used = gates()
    if free < 25 or used > 5000: print(f"gate: free {free}% swap {used:.0f} MB, not starting {j['tag']}"); break
    env = dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.14", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.14", OMP_NUM_THREADS="2")
    cmd = ["nice", "-n", "10", "/usr/bin/time", "-l", sys.executable, "-I", os.path.join(H, "arena", "env", "train.py"), *j["args"],
           "--device", "mps", "--threads", "1", "--tag", j["tag"], "--out", OUT]
    s = time.time(); p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    rss = re.search(r"(\d+)\s+maximum resident set size", p.stderr); rss = int(rss.group(1)) / 2**20 if rss else -1
    open(os.path.join(H, "runs.log"), "a").write(f"{j['tag']} rc={p.returncode} {time.time()-s:.0f}s rss={rss:.0f}MB free={free}% swap={used:.0f}MB\n")
    print(j["tag"], "rc", p.returncode, f"{time.time()-s:.0f}s", f"rss {rss:.0f} MB", flush=True)
    if p.returncode != 0:
        open(KILLED, "a").write(j["tag"] + "\n"); print(p.stderr[-1500:]); break
