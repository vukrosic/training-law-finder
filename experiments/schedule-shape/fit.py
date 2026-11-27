"""within-world fixed-effect fits of L = mu_world + f(schedule, m, w); score = RMSE of predicted gain vs the
const run of the same world and peak, leave-one-width-out (score 1) and in-sample."""
import pickle, collections, numpy as np, sys, os
from scipy.optimize import least_squares
o=pickle.load(open(os.environ.get('CACHE','/tmp/schedule_shape.pkl'),'rb'))
o=[r for r in o if np.isfinite(r['L'])]
if os.environ.get('CLEAN'):
    _W=collections.defaultdict(list)
    for r in o: _W[(r['rd'],r['w'],r['f'],r['a'],r['var'],r['T'])].append(r)
    o=[r for v in _W.values() if all(x['rp'][-int(0.1*x['T']):].sum()==0 for x in v) for r in v]
W=collections.defaultdict(list)
for r in o: W[(r['rd'],r['w'],r['f'],r['a'],r['var'],r['T'])].append(r)
keys=list(W); wid=np.array([k[1] for k in keys])
rows=[r for k in keys for r in W[k]]; gi=np.concatenate([[i]*len(W[k]) for i,k in enumerate(keys)])
L=np.array([r['L'] for r in rows]); n=len(rows); G=len(keys)
# pair index: (row, const row same world same m)
pi=[];pj=[]
off=0
for i,k in enumerate(keys):
    v=W[k]; ref={r['m']:off+j for j,r in enumerate(v) if r['sched']=='const'}
    for j,r in enumerate(v):
        if r['sched']!='const' and r['m'] in ref: pi.append(off+j); pj.append(ref[r['m']])
    off+=len(v)
pi=np.array(pi);pj=np.array(pj); pw=np.array([rows[i]['w'] for i in pi])
# features
m=np.array([r['m'] for r in rows]); lnm=np.log(m); w=np.array([r['w'] for r in rows]); lnw=np.log(w)-np.log(64)
T=np.array([r['T'] for r in rows]); share=np.array([r['share'] for r in rows])
const=np.array([r['sched']=='const' for r in rows])
LAM=float(os.environ.get('LAM','0.99'))
def curves():
    C=[r['curve'] for r in rows]; return C
C=curves()
endf=np.array([c[-1] for c in C])
RP=[r['rp']/r['batch'] for r in rows]   # replayed sentences per sequence at each branch step
RTOT=np.array([x.sum() for x in RP])/(T-20)
LR_=float(os.environ.get('LR_','0.95'))
def ema_end(arrs,lam):
    out=np.empty(len(arrs))
    for t,c in enumerate(arrs):
        e=0.0
        for x in c: e=lam*e+(1-lam)*x
        out[t]=e
    return out
REMA=ema_end(RP,LR_)
REMAL=ema_end([a*c for a,c in zip(RP,C)],LR_)
# Tissue S2 (annealing area with momentum, per unit peak): S2 = sum_i sum_{k<=i} (eta_{k-1}-eta_k) lam^(i-k)
def S2_of(lam):
    out=np.empty(n)
    for t,c in enumerate(C):
        d=np.concatenate([[0.0],c[:-1]-c[1:]])   # eta_{k-1}-eta_k
        mom=0.0; s=0.0
        for x in d: mom=mom*lam+x; s+=mom
        out[t]=s
    return out
cache={}
def EMA_of(lam):
    out=np.empty(n)
    for t,c in enumerate(C):
        e=c[0]
        for x in c[1:]: e=lam*e+(1-lam)*x
        out[t]=e
    return out
def S2(lam):
    if F in('noise','noisew','bowl_ema','bowl_emag','emag_rp','noise_rp','full','full_tot','rp_only','full3','rp3','rp3pk','full3pk','bowl_ema1','ema1_rp','pk_ema1'):
        k=('e',round(float(lam),4))
        if k not in cache: cache[k]=EMA_of(lam)
        return cache[k]
    return S2t(lam)
def S2t(lam):
    k=round(float(lam),4)
    if k not in cache: cache[k]=S2_of(k)
    return cache[k]
S1=share*(T-20)
# multi-power law pieces, grouped by branch length: drops d_k and suffix sums S_k (per unit peak)
MP={}
for t in sorted(set(T)):
    idx=np.where(T==t)[0]; Cm=np.stack([C[i] for i in idx])
    d=np.concatenate([np.zeros((len(idx),1)),Cm[:,:-1]-Cm[:,1:]],1)
    Sk=np.cumsum(Cm[:,::-1],1)[:,::-1]
    MP[t]=(idx,Cm,d,Sk)
def mpl_LD(B,Cc,be,ga):
    out=np.zeros(n)
    for t,(idx,Cm,d,Sk) in MP.items():
        mm=m[idx][:,None]; eta=np.maximum(mm*Cm,1e-6)
        x=eta**(-ga)*mm*Sk
        out[idx]=B*(mm*d*(1-(Cc*x+1)**(-be))).sum(1)
    return out   # per unit peak, branch steps
F=os.environ.get('F','bowl')
def f(p):
    if F=='bowl':      # area only: bowl in ln(m*share)
        c,pc,k=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x
    if F=='bowlpeak':  # bowl in ln m (peak only), schedule ignored
        c,pc,k=p; x=lnm-pc-k*lnw; return c*x*x
    if F=='bowl_end':  # area bowl + end-lr term: e*ln(end/peak floor)
        c,pc,k,e=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+e*(1-endf)
    if F=='bowl_s2':   # area bowl - C*m*S2/(T-20)
        c,pc,k,cc=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x-cc*m*S2(LAM)/ (T-20)
    if F=='bowl_s2r':   # area bowl - C*S2 relative (no m)
        c,pc,k,cc=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x-cc*S2(LAM)/(T-20)
    if F=='tissue':    # L = A (S0 + m S1)^-alpha - C m S2   (Tissue et al. 2024), S in base-lr steps
        a0,al,cc,s0=p; return np.exp(a0-al*np.log(np.exp(s0)+m*S1))-cc*m*S2(LAM)
    if F=='tissue_bowl':
        A,al,cc,s0,c,pc=p; return A*(np.exp(s0)+m*S1)**(-al)-cc*m*S2(LAM)+c*(lnm-pc)**2
    if F=='noise':     # A (S0 + m S1)^-alpha + kappa m^g * EMA_tau(end lr)   (S in base-lr steps)
        A,al,s0,ka,g=p; return A*(np.exp(s0)+m*S1)**(-al)+ka*np.exp(g*lnm)*S2(LAM)
    if F=='noisew':
        A,al,s0,ka,g,kw=p; return A*(np.exp(s0)+m*S1)**(-al)+ka*np.exp(g*lnm+kw*lnw)*S2(LAM)
    if F=='bowl_ema':  # area bowl + kappa*(ema end)
        c,pc,k,ka=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+ka*S2(LAM)
    if F=='bowl_emag':
        c,pc,k,ka,g=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+ka*np.exp(g*lnm)*S2(LAM)
    if F=='emag_rp':
        c,pc,k,ka,g,r1,r2=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+ka*np.exp(g*lnm)*S2(LAM)+r1*RTOT+r2*REMA
    if F=='noise_rp':
        A,al,s0,ka,g,r1,r2=p; return A*(np.exp(s0)+m*S1)**(-al)+ka*np.exp(g*lnm)*S2(LAM)+r1*RTOT+r2*REMA
    if F=='full':      # area bowl + lr-noise at end + replay pushed by the lr near the end
        c,pc,k,ka,g,rh,gr=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+ka*np.exp(g*lnm)*S2(LAM)+rh*np.exp(gr*lnm)*REMAL
    if F=='full_tot':
        c,pc,k,ka,g,rh,gr,r1=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+ka*np.exp(g*lnm)*S2(LAM)+rh*np.exp(gr*lnm)*REMAL+r1*RTOT
    if F=='rp_only':   # area bowl + replay term, no lr-noise term
        c,pc,k,rh,gr=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+rh*np.exp(gr*lnm)*REMAL
    if F=='full3':     # full + cubic in the bowl (steeper above the best lr)
        c,pc,k,ka,g,rh,gr,c3=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+c3*x**3+ka*np.exp(g*lnm)*S2(LAM)+rh*np.exp(gr*lnm)*REMAL
    if F=='rp3':       # area bowl with cubic + replay, no lr-noise term
        c,pc,k,rh,gr,c3=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+c3*x**3+rh*np.exp(gr*lnm)*REMAL
    if F=='rp3pk':     # same but bowl in ln(peak) -- does the area matter at all?
        c,pc,k,rh,gr,c3=p; x=lnm-pc-k*lnw; return c*x*x+c3*x**3+rh*np.exp(gr*lnm)*REMAL
    if F=='full3pk':
        c,pc,k,ka,g,rh,gr,c3=p; x=lnm-pc-k*lnw; return c*x*x+c3*x**3+ka*np.exp(g*lnm)*S2(LAM)+rh*np.exp(gr*lnm)*REMAL
    if F=='rp4':       # area bowl + replay pushed by the lr (absolute lr, m^1), 4 constants
        c,pc,k,rh=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+rh*m*REMAL
    if F=='rp4r':      # replay term ignores the peak (relative lr only)
        c,pc,k,rh=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+rh*REMAL
    if F=='rp4n':      # replay term ignores the lr entirely (just late replay load)
        c,pc,k,rh=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+rh*REMA
    if F=='tissue_rp':
        a0,al,cc,s0,rh,gr=p; return np.exp(a0-al*np.log(np.exp(s0)+m*S1))-cc*m*S2(LAM)+rh*np.exp(gr*lnm)*REMAL
    if F=='pow_rp':    # Tissue S1 power law without S2, + lr-weighted late replay
        a0,al,s0,rh,gr=p; return np.exp(a0-al*np.log(np.exp(s0)+m*S1))+rh*np.exp(gr*lnm)*REMAL
    if F=='pow':
        a0,al,s0=p; return np.exp(a0-al*np.log(np.exp(s0)+m*S1))
    if F=='bowl_ema1':   # area bowl + kappa * m * EMA(end lr): 4 constants
        c,pc,k,ka=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+ka*m*S2(LAM)
    if F=='ema1_rp':     # + lr-weighted late replay: 6 constants
        c,pc,k,ka,rh,gr=p; x=lnm+np.log(share)-pc-k*lnw; return c*x*x+ka*m*S2(LAM)+rh*np.exp(gr*lnm)*REMAL
    if F=='mpl':       # Luo et al. 2025 multi-power law: A (S_W + S1)^-alpha - LD
        a0,al,s0,lB,lC,be,ga=p; return np.exp(a0-al*np.log(np.exp(s0)+m*S1))-mpl_LD(np.exp(lB),np.exp(lC),be,ga)
    if F=='mpl_rp':
        a0,al,s0,lB,lC,be,ga,rh,gr=p; return np.exp(a0-al*np.log(np.exp(s0)+m*S1))-mpl_LD(np.exp(lB),np.exp(lC),be,ga)+rh*np.exp(gr*lnm)*REMAL
    if F=='pk_ema1':     # bowl in ln(peak) + kappa * m * EMA(end lr)
        c,pc,k,ka=p; x=lnm-pc-k*lnw; return c*x*x+ka*m*S2(LAM)
    raise SystemExit(F)
P0={'bowl':[0.05,0,0],'bowlpeak':[0.05,0,0],'bowl_end':[0.05,0,0,-0.2],'bowl_s2':[0.05,0,0,0.2],'bowl_s2r':[0.05,0,0,0.2],
    'tissue':[0.0,0.5,0.001,3.0],'tissue_bowl':[1.0,0.5,0.001,3.0,0.05,0.0],'noise':[1.0,0.3,0.0,0.2,1.0],'noisew':[1.0,0.3,0.0,0.2,1.0,0.0],'bowl_ema':[0.05,0,0,0.2],'bowl_emag':[0.05,0,0,0.2,0.5],'emag_rp':[0.08,0.25,0.18,0.3,0.3,0,0],'noise_rp':[1795,1.8,3.9,0.3,0.35,0,0],'full':[0.08,0.25,0.18,0.1,0.3,0.1,0.5],'full_tot':[0.08,0.25,0.18,0.1,0.3,0.1,0.5,0],'rp_only':[0.08,0.25,0.18,0.1,0.5],'full3':[0.08,0.2,0.18,0.05,0.35,0.16,0.29,0.0],'tissue_rp':[0.0,0.5,0.001,3.0,0.2,0.3],'pow_rp':[7.6,1.9,3.9,0.24,0.35],'pow':[7.6,1.9,3.9],'bowl_ema1':[0.08,0.3,0.25,0.09],'ema1_rp':[0.08,0.3,0.25,0.09,0.2,0.3],'mpl':[7.6,1.9,3.9,-2.0,0.0,0.5,0.5],'mpl_rp':[17.3,4.0,4.2,-1.7,-4.8,4.9,1.9,0.2,0.3],'pk_ema1':[0.08,0.3,0.25,0.09],'rp4':[0.08,0.14,0.18,0.1],'rp4r':[0.08,0.14,0.18,0.1],'rp4n':[0.08,0.14,0.18,0.1],'rp3':[0.08,0.14,0.18,0.18,0.28,0.0],'rp3pk':[0.08,0.14,0.18,0.18,0.28,0.0],'full3pk':[0.08,0.2,0.18,0.05,0.35,0.16,0.29,0.0]}[F]
def resid(p,mask):
    r=L-f(p); r=np.where(mask,r,0.0)
    s=np.bincount(gi,r,G); c=np.bincount(gi,mask.astype(float),G); mu=s/np.maximum(c,1)
    return (r-mu[gi])[mask]
def fit(mask):
    lb=[-np.inf]*len(P0); ub=[np.inf]*len(P0)
    if F.startswith('tissue') or F.startswith('pow') or F.startswith('mpl'):
        lb[1],ub[1]=0.0,4.0; j=2 if (F.startswith('pow') or F.startswith('mpl')) else 3; lb[j],ub[j]=-5.0,9.0
    if F.startswith('mpl'): lb[5],ub[5]=0.01,5.0; lb[6],ub[6]=0.0,2.0; lb[4],ub[4]=-8,8; lb[3],ub[3]=-10,5
    return least_squares(resid,P0,args=(mask,),bounds=(lb,ub),max_nfev=600).x
def pair_rmse(p,pm):
    fp=f(p); e=(fp[pi]-fp[pj])-(L[pi]-L[pj]); return np.sqrt(np.mean(e[pm]**2))
allm=np.ones(n,bool)
p=fit(allm); ins=pair_rmse(p,np.ones(len(pi),bool))
errs=[];out=[]
for ww in ([] if os.environ.get('NOLOWO') else sorted(set(w))):
    pm=pw==ww
    if pm.sum()==0: continue
    q=fit(w!=ww); r=pair_rmse(q,pm); out.append((ww,r,pm.sum())); errs.append(r)
s1=np.mean(errs) if errs else float('nan')
if os.environ.get('HOLD')=='round':   # leave-one-round-out: every round has its own replay plans
    rd=np.array([r['rd'] for r in rows]); prd=rd[pi]; E=[];N=[]
    for g in sorted(set(prd)):
        pm=prd==g
        if pm.sum()<20: continue
        q=fit(rd!=g); r=pair_rmse(q,pm); E.append(r); N.append(pm.sum())
        if os.environ.get('PG'): print('  round %-8s pairs %5d rmse %.4f'%(g,pm.sum(),r))
    E=np.array(E);N=np.array(N)
    print('%-12s leave-one-round-out: %d rounds, mean %.4f, pair-weighted %.4f'%(F,len(E),E.mean(),np.sqrt((N*E**2).sum()/N.sum())))
print('%-12s score1 %.4f in-sample %.4f  params %s'%(F+('' if not os.environ.get('LR_') else ' lr_=%s'%os.environ['LR_'])+('' if 'S2' not in F and 's2' not in F and 'tissue' not in F else ' lam=%s'%LAM),s1,ins,np.round(p,4)))
if os.environ.get('PG'): print('  '+'  '.join('w%d %.3f(%d)'%x for x in out))
if os.environ.get('DIAG'):
    fp=f(p); e=(fp[pi]-fp[pj])-(L[pi]-L[pj])
    D=collections.defaultdict(list)
    for t,i in enumerate(pi):
        r=rows[i]; D[(r['sched'],r['mlf'],r['dc'],r['m'])].append(e[t])
    for k in sorted(D,key=str):
        if len(D[k])>=20: print('  %-28s n=%5d bias %+.3f rmse %.3f'%(k,len(D[k]),np.mean(D[k]),np.sqrt(np.mean(np.square(D[k])))))
    V=collections.defaultdict(list)
    for t,i in enumerate(pi): V[rows[i]['var'].split('|')[0] or '-'].append(e[t])
    print('  by variant: '+'  '.join('%s %+.3f/%.3f(%d)'%(k,np.mean(v),np.sqrt(np.mean(np.square(v))),len(v)) for k,v in sorted(V.items()) if len(v)>=20))
    V=collections.defaultdict(list)
    for t,i in enumerate(pi): V[rows[i]['rd']].append(e[t])
    print('  by round: '+'  '.join('%s %+.3f/%.3f(%d)'%(k,np.mean(v),np.sqrt(np.mean(np.square(v))),len(v)) for k,v in sorted(V.items()) if len(v)>=20))
