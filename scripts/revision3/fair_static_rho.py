import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repository root

import glob, numpy as np, pandas as pd
from scipy import stats
R=_os.path.join(_ROOT, 'results', 'per_image') + _os.sep; O=_os.path.join(_ROOT, 'results', 'revision3') + _os.sep
D=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R+'static_rho__s*__*.csv'))])
order=['bcp','bcp_rho0.2','hard_bcp','hard_bcp_rho0.2','rate_cal','rate_cal_rho0.2','elem_cal','elem_cal_rho0.2']
rows=[]
for ds in ['bdd100k','kodak']:
    for B in [5.0,10.0,20.0,50.0]:
        for m in order:
            x=D[(D.dataset==ds)&(D.B==B)&(D.method==m)]
            if not len(x): continue
            g=x.groupby('seed'); f=lambda v,fmt: fmt.format(v.mean())+(' ± '+fmt.format(v.std(ddof=1)) if len(v)>1 else '')
            rows.append({'dataset':ds,'B':B,'method':m,'seeds':x.seed.nunique(),'n':len(x),'PSNR':f(g.psnr.mean(),'{:.2f}'),'MS-SSIM':f(g.ms_ssim.mean(),'{:.4f}'),'bpp':f(g.bpp.mean(),'{:.3f}'),'miss_%':f(100*g.violation.mean(),'{:.2f}'),'miss_pooled':f'{int(x.violation.sum())}/{len(x)}'})
S=pd.DataFrame(rows); S.to_csv(O+'fair_static_rho_main.csv',index=False)
pt=[]
def pair(ds,B,a,b):
    x=D[(D.dataset==ds)&(D.B==B)&(D.method==a)]; y=D[(D.dataset==ds)&(D.B==B)&(D.method==b)]
    m=x.merge(y,on=['seed','image'],suffixes=('_a','_b'))
    if not len(m): return None
    dp=m.psnr_a-m.psnr_b; n10=int(((m.violation_a==1)&(m.violation_b==0)).sum()); n01=int(((m.violation_a==0)&(m.violation_b==1)).sum())
    t=stats.ttest_rel(m.psnr_a,m.psnr_b).pvalue if dp.abs().sum()>0 else float('nan'); tm=stats.ttest_rel(m.ms_ssim_a,m.ms_ssim_b).pvalue if (m.ms_ssim_a-m.ms_ssim_b).abs().sum()>0 else float('nan')
    return {'dataset':ds,'B':B,'A':a,'ref':b,'n':len(m),'dPSNR':round(dp.mean(),3),'p_t_PSNR':float(f'{t:.2g}'),'dMSSSIM':round((m.ms_ssim_a-m.ms_ssim_b).mean(),4),'p_t_MSSSIM':float(f'{tm:.2g}'),'miss_A_only':n10,'miss_ref_only':n01,'p_McNemar':float(f'{stats.binomtest(min(n10,n01),n10+n01).pvalue:.2g}') if n10+n01 else 1.0}
for ds in ['bdd100k','kodak']:
    for B in [5.0,10.0,20.0,50.0]:
        for a,b in [('rate_cal','bcp'),('elem_cal','bcp'),('hard_bcp','bcp'),('bcp_rho0.2','bcp'),('hard_bcp_rho0.2','bcp_rho0.2'),('rate_cal_rho0.2','bcp_rho0.2'),('elem_cal_rho0.2','bcp_rho0.2'),('elem_cal_rho0.2','rate_cal_rho0.2')]:
            r=pair(ds,B,a,b)
            if r: pt.append(r)
P=pd.DataFrame(pt); P.to_csv(O+'fair_static_rho_paired.csv',index=False)
print(S.to_string(index=False)); print(P.to_string(index=False))
