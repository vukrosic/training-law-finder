"""Measured maps for the schedule-shape study. usage: CACHE=/tmp/schedule_shape.pkl python3 map.py
Part 1: clean worlds (no replayed sentence in the last 10% of steps in any run of the world): loss of each
schedule and peak against the constant run of the same world and peak (const rows: against const m=1).
Part 2: width 64, cosine to 0 at m=1 against constant at m=1, by round: the constant run's loss follows the
share of replayed sentences in the last 30 steps."""
import os
import pickle, collections, numpy as np
o=pickle.load(open(os.environ.get('CACHE','/tmp/schedule_shape.pkl'),'rb'))
W=collections.defaultdict(list)
for r in o: W[(r['rd'],r['w'],r['f'],r['a'],r['var'],r['T'])].append(r)
M=collections.defaultdict(list)
cw=0
for k,v in W.items():
    if not all(r['rp'][-int(0.1*r['T']):].sum()==0 for r in v): continue
    cw+=1
    ref={r['m']:r['L'] for r in v if r['sched']=='const'}
    for r in v:
        if r['sched']!='const' and r['m'] in ref:
            M[(r['var'].split('|')[0],r['sched'],r['mlf'],r['dc'],r['m'])].append(r['L']-ref[r['m']])
        if r['sched']=='const' and 1.0 in ref: M[(r['var'].split('|')[0],'const',r['m'])].append(r['L']-ref[1.0])
print('clean worlds',cw)
for k in sorted(M,key=str):
    if len(M[k])>=4: print('%-34s n=%3d  %+.3f'%(k,len(M[k]),np.mean(M[k])))

print('== by round (w64, cos mn0 m1 vs const m1)')
W=collections.defaultdict(list)
for r in o: W[(r['rd'],r['w'],r['f'],r['a'],r['var'],r['T'])].append(r)
D=collections.defaultdict(list); Lc=collections.defaultdict(list); info={}
for k,v in W.items():
    ref={r['m']:r for r in v if r['sched']=='const'}
    for r in v:
        if r['sched']=='cos' and r['mlf']==0.0 and r['m']==1.0 and 1.0 in ref and r['w']==64:
            key=(r['rd'],r['var'].split('|')[0]); D[key].append(r['L']-ref[1.0]['L']); Lc[key].append(ref[1.0]['L'])
            info[key]=(r['layers'],r['batch'],r['T'],ref[1.0]['rp'][-30:].sum()/ref[1.0]['rp'].sum(), r['rp'][-30:].sum()/r['rp'].sum())
for k in sorted(D): print('%-14s n=%3d gain %+.3f  Lconst %.3f  cosL %.3f  %s last10%%share const %.2f cos %.2f'%(str(k),len(D[k]),np.mean(D[k]),np.mean(Lc[k]),np.mean(Lc[k])+np.mean(D[k]),info[k][:3],info[k][3],info[k][4]))
