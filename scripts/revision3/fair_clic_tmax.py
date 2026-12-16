import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repository root

import pandas as pd, numpy as np
from scipy import stats
R=_os.path.join(_ROOT, 'results', 'per_image') + _os.sep; O=_os.path.join(_ROOT, 'results', 'revision3') + _os.sep
pd.set_option('display.width',250)
# ---- CLIC
rows=[]; L={}
for s in range(3):
    p=pd.read_csv(R+f'pack_fullclic__static_l0.001_s{s}__clic.csv'); st=pd.read_csv(R+f'static_l0.001_s{s}__clic.csv'); pr=pd.read_csv(R+f'proposed_l0.001_k10_s{s}__clic.csv')
    for name,d in [('old BCP',pr[pr['mode']=='bcp']),('hard_bcp',st[st['mode']=='hard_bcp']),('rate:cal',p[p.variant=='rate:cal']),('elem:cal',p[p.variant=='elem:cal']),('static (no budget)',st[st['mode']=='static'])]:
        d=d.rename(columns={'actual_bpp':'bpp','latency_ms':'lat','violation':'viol'}); L.setdefault(name,[]).append(d.assign(seed=s)[['image','B','seed','psnr','ms_ssim','bpp','lat','viol']])
for name,l in L.items():
    d=pd.concat(l)
    for B in [5.,10.,20.,50.]:
        x=d[d.B==B]; g=x.groupby('seed')
        f=lambda v,fmt: fmt.format(v.mean())+' ± '+fmt.format(v.std(ddof=1))
        rows.append({'method':name,'B':B,'n_img':x.image.nunique(),'PSNR':f(g.psnr.mean(),'{:.2f}'),'MS-SSIM':f(g.ms_ssim.mean(),'{:.4f}'),'bpp':f(g.bpp.mean(),'{:.3f}'),'lat_ms':f(g.lat.mean(),'{:.1f}'),'viol_%':f(100*g.viol.mean(),'{:.1f}'),'viol_pooled':f'{int(x.viol.sum())}/{len(x)}'})
CL=pd.DataFrame(rows); CL.to_csv(O+'fair_clic_main.csv',index=False)
pt=[]
for a,b in [('rate:cal','old BCP'),('elem:cal','old BCP'),('elem:cal','rate:cal'),('rate:cal','hard_bcp')]:
    for B in [5.,10.,20.,50.]:
        A=pd.concat(L[a]); Bm=pd.concat(L[b]); m=A[A.B==B].merge(Bm[Bm.B==B],on=['seed','image'],suffixes=('_a','_b')); dp=m.psnr_a-m.psnr_b
        n10=int(((m.viol_a==1)&(m.viol_b==0)).sum()); n01=int(((m.viol_a==0)&(m.viol_b==1)).sum())
        t=stats.ttest_rel(m.psnr_a,m.psnr_b).pvalue if dp.abs().sum()>0 else float('nan')
        pt.append({'A':a,'ref':b,'B':B,'n':len(m),'dPSNR':round(dp.mean(),3),'p_t':float(f'{t:.2g}'),'dMSSSIM':round((m.ms_ssim_a-m.ms_ssim_b).mean(),4),'viol_A_only':n10,'viol_ref_only':n01,'p_McNemar':float(f'{stats.binomtest(min(n10,n01),n10+n01).pvalue:.2g}') if n10+n01 else 1.0})
CP=pd.DataFrame(pt); CP.to_csv(O+'fair_clic_paired.csv',index=False)
print(CL.to_string(index=False)); print(CP.to_string(index=False))
# ---- Tmax sweep
T=[]
for tm in [50,75,100,150]:
    d=pd.read_csv(R+f'pack_tmax{tm}__static_l0.001_s0__bdd100k.csv'); d['Tmax']=tm; T.append(d)
T=pd.concat(T)
TS=T.groupby(['Tmax','variant','B']).agg(n=('image','nunique'),PSNR=('psnr','mean'),MS=('ms_ssim','mean'),bpp=('actual_bpp','mean'),k=('k','mean'),viol=('violation',lambda v:100*v.mean()),passes=('passes','mean')).round(3).reset_index()
TS.to_csv(O+'fair_tmax_sweep_learned.csv',index=False); print(TS.to_string(index=False))
# conventional RC at same Tmax/B on the same 60 images (CPU times as recorded)
cv=pd.read_csv(R+'conventional__bdd100k.csv'); cv=cv[cv.codec!='jpeg2000_rc']
rowsC=[]
for tm in [50,75,100,150]:
    for B in [2.,3.,5.,10.,20.]:
        for c in ['jpeg','webp','jpeg2000','avif']:
            q=cv[cv.codec==c]; n=q.image.nunique(); q2=q.assign(lat=q.t_enc_ms+q.bits/(B*1000)+q.t_dec_ms)
            best=q2[q2.lat<=tm].sort_values('psnr').groupby('image').tail(1)
            rowsC.append({'Tmax':tm,'B':B,'codec':c.upper(),'n_img':n,'fit_%':round(100*best.image.nunique()/n,1),'PSNR_fit':round(best.psnr.mean(),2) if len(best) else np.nan,'bpp_fit':round(best.bpp.mean(),3) if len(best) else np.nan})
CV=pd.DataFrame(rowsC); CV.to_csv(O+'fair_tmax_sweep_conventional.csv',index=False)
# side-by-side summary: learned rate:0 (closed loop) PSNR vs best conventional that fits (all images fit only)
piv=TS[TS.variant=='rate:0'].pivot(index='B',columns='Tmax',values='PSNR'); print('learned rate:0 PSNR'); print(piv)
for c in ['JPEG','WEBP','AVIF','JPEG2000']:
    print(c, 'fit% / PSNR'); print(CV[CV.codec==c].assign(v=lambda x:x['fit_%'].astype(str)+' / '+x.PSNR_fit.astype(str)).pivot(index='B',columns='Tmax',values='v'))
