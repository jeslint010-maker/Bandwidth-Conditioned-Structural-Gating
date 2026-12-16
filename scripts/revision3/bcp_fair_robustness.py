#!/usr/bin/env python3
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repository root
"""Fair robustness aggregation (2026-12-12). Reads results/per_image/trace__opB_s*_scaled_e*_d*_pack_rho.csv (all methods in ONE run per condition,
same frames) and writes results/revision3/bcp_fair_robustness*.csv + .md"""
import glob, re, numpy as np, pandas as pd
from scipy import stats
R=_os.path.join(_ROOT, 'results', 'per_image') + _os.sep; O=_os.path.join(_ROOT, 'results', 'revision3') + _os.sep
frames=[]
for f in sorted(glob.glob(R+'trace__opB_s*_scaled_e*_d*_pack_rho.csv')):
    m=re.search(r'_s(\d)_scaled_e([+-][\d.]+)_d(\d+)_pack_rho',f)
    if not m: continue
    d=pd.read_csv(f,usecols=['trace','t','method','psnr','ms_ssim','violation','actual_bits']); d['seed']=int(m[1]); d['e']=float(m[2]); d['d']=int(m[3]); frames.append(d)
D=pd.concat(frames); D['cond']=D.apply(lambda r:('exact' if r.e==0 and r.d==0 else (f'delay{r.d}' if r.d else f'e{r.e:+.1f}')),axis=1)
rows=[]
for (cond,meth),g in D.groupby(['cond','method']):
    rows.append({'cond':cond,'method':meth,'seeds':'/'.join(map(str,sorted(g.seed.unique()))),'n':len(g),'miss_%':round(100*g.violation.mean(),2),'PSNR':round(g.psnr.mean(),2),'MS-SSIM':round(g.ms_ssim.mean(),4),'p10_PSNR':round(float(np.percentile(g.psnr,10)),2),'kbit':round(g.actual_bits.mean()/1000,1)})
S=pd.DataFrame(rows); S.to_csv(O+'bcp_fair_robustness_summary.csv',index=False)
def pair(a,b,cond):
    x=D[(D.cond==cond)&(D.method==a)]; y=D[(D.cond==cond)&(D.method==b)]
    m=x.merge(y,on=['seed','trace','t'],suffixes=('_a','_b'))
    if not len(m): return None
    n10=int(((m.violation_a==1)&(m.violation_b==0)).sum()); n01=int(((m.violation_a==0)&(m.violation_b==1)).sum())
    pm=stats.binomtest(min(n10,n01),n10+n01,0.5).pvalue if n10+n01 else 1.0
    dp=m.psnr_a-m.psnr_b
    return {'cond':cond,'A':a,'B':b,'seeds':'/'.join(map(str,sorted(m.seed.unique()))),'n':len(m),'miss_A_%':round(100*m.violation_a.mean(),2),'miss_B_%':round(100*m.violation_b.mean(),2),
            'only_A_missed':n10,'only_B_missed':n01,'p_McNemar':float(f'{pm:.2g}'),'dPSNR(A-B)':round(dp.mean(),2),'p_t':float(f'{stats.ttest_rel(m.psnr_a,m.psnr_b).pvalue:.2g}')}
P=[]
conds=['exact','delay3','e+0.2','e-0.2','e+0.1','e+0.3']
for c in conds:
    for a,b in [('elem_cal_rho0.2','bcp_rho0.2'),('rate_cal_rho0.2','bcp_rho0.2'),('hard_bcp_rho0.2','bcp_rho0.2'),('elem_cal','bcp'),('rate_cal','bcp'),('hard_bcp','bcp'),('elem_cal_rho0.2','elem_cal'),('bcp_rho0.2','bcp'),
                ('elem_cal_rho0.1','bcp_rho0.1'),('elem_cal_rho0.3','bcp_rho0.3'),('elem_cal_rho0.2','rate_cal_rho0.2')]:
        r=pair(a,b,c)
        if r: P.append(r)
P=pd.DataFrame(P); P.to_csv(O+'bcp_fair_robustness_paired.csv',index=False)
with open(O+'bcp_fair_robustness.md','w') as fh:
    for c in conds:
        s=S[S.cond==c]
        if len(s): fh.write(f'\n#### {c}: pooled over available seeds\n\n'+s.drop(columns='cond').to_markdown(index=False)+'\n')
    fh.write('\n#### paired comparisons\n\n'+P.to_markdown(index=False)+'\n')
print(S.to_string(index=False)); print(P.to_string(index=False))
