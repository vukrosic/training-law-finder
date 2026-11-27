"""Build the analysis cache for the schedule-shape study from the run table and the replay plans.

usage: python3 prep.py RUNS.jsonl.gz RP_DIR CACHE.pkl
  RUNS   the full run table (data/llm/runs.jsonl.gz, from Hugging Face vukrosic/training-laws-research)
  RP_DIR the replay plans of the spacing-learn runs (one <tag>.json per run, written by sl.py)
Keeps the 14,242 rows of family `sl`: branched runs that share steps 0-19 (a checkpoint per world) and then
run their own learning-rate schedule and peak. For each row it stores the lr curve of the branch (steps 20..T-1,
per unit peak, from the trainer's lr_at rules) and the replayed fact sentences at each branch step.
"""
import gzip, json, math, os, pickle, re, sys
import numpy as np

runs, rp_dir, out_path = sys.argv[1:4]
pat = re.compile(r'^sl_(.+?)_w(\d+)_f(\d+)_a(\d+)_(.*?)(const|cos|wsd)_m([\d.]+)_mn([\d.]+)_dc([\d.]+)(.*)$')
B = 20   # shared trunk steps


def lr_curve(r):
    T, wu, mn = r['T'], r['wu'], r['mlf']; out = np.empty(T)
    for s in range(T):
        if s < wu: out[s] = (s + 1) / wu; continue
        if r['sched'] == 'wsd':
            d0 = T - int(round(r['dc'] * T)); out[s] = 1.0 if s < d0 else 1 - (1 - mn) * (s - d0 + 1) / (T - d0)
        elif r['sched'] == 'const': out[s] = 1.0
        else:
            q = (s - wu) / max(1, T - wu); out[s] = mn + (1 - mn) * 0.5 * (1 + math.cos(math.pi * q))
    return out


out = []
for line in gzip.open(runs):
    r = json.loads(line)
    if r.get('family') != 'sl': continue
    m = pat.match(r['tag'])
    if not m: continue
    rd, w, f, a, var, s, mul, mn, dc, suf = m.groups()
    var = (var.rstrip('_') + '|' + suf) if suf else var.rstrip('_')
    o = dict(tag=r['tag'], rd=rd, w=int(w), f=int(f), a=int(a), var=var, sched=r['sched'], m=float(mul), T=r['steps'],
             mlf=r['min_lr_frac'], dc=r['decay'], wu=r['warmup'], L=r['val_loss'], layers=r['layers'], batch=r['batch'])
    c = lr_curve(o); o['curve'] = c[B:]; o['share'] = float(c[B:].mean())
    d = json.load(open(os.path.join(rp_dir, r['tag'] + '.json'))); rp = np.zeros(o['T'])
    for st, v in d['steps'].items():
        if int(st) < o['T']: rp[int(st)] += len(v)
    o['rp'] = rp[B:]
    out.append(o)
pickle.dump(out, open(out_path, 'wb'))
print(len(out), 'rows ->', out_path)
