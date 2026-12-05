#!/bin/sh
# One optimizer experiment, one line appended to runs.tsv.
# usage (from speedrun/tracks/lm-tiny/): OPT=sink SINK=3 LR_MUON=0.1 MUON_MOM=0.5 MICRO=8 experiments/optimizer/run.sh my-label 1e14
# VD = validation docs (default 200; 0 = all 1,000).
out=$(python3 experiments/optimizer/optim.py --budget ${2:-1e14} --val-docs ${VD:-200} 2>&1)
r=$(echo "$out" | grep '^result' | sed 's/^result //')
[ -z "$r" ] && { echo "$out" | tail -5; exit 1; }
knobs=$(for k in $(grep -o 'E("[A-Z_0-9]*"' experiments/optimizer/optim.py | cut -d'"' -f2 | sort -u); do
  [ "$k" != MICRO ] && v=$(printenv "$k") && printf '%s=%s ' "$k" "$v"; done)
echo "$r" | python3 -c "
import json, sys; d = json.load(sys.stdin)
print('\t'.join(['$1', f\"{d['budget']:.0e}\", str(d['val_docs']), str(d['steps']), str(d['val_bpb']), str(d['train_seconds']), '$knobs'.strip()]))" | tee -a experiments/optimizer/runs.tsv
