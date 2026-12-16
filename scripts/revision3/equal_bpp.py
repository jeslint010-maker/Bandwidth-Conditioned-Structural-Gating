import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repository root

import pandas as pd, numpy as np
R=_os.path.join(_ROOT, 'results', 'per_image') + _os.sep
out=[]
for ds in ['bdd100k','kodak']:
    cv=pd.read_csv(R+f'conventional__{ds}.csv'); cv=cv[cv.codec.isin(['jpeg','webp','jpeg2000','avif'])]
    imgs=sorted(cv.image.unique())
    d=pd.concat([pd.read_csv(R+f'pack_full__static_l0.001_s{s}__{ds}.csv') for s in range(3)]); d=d[d.image.isin(imgs)]
    for v in ['rate:cal','elem:cal']:
        for B in [5.0,10.0,20.0,50.0]:
            x=d[(d.variant==v)&(d.B==B)].groupby('image').agg(bpp=('actual_bpp','mean'),psnr=('psnr','mean'))
            for c in ['jpeg','webp','jpeg2000','avif']:
                q=cv[cv.codec==c]; diffs=[]
                for im,row in x.iterrows():
                    g=q[q.image==im].sort_values('bpp')
                    if len(g)<3 or not (g.bpp.min()<=row.bpp<=g.bpp.max()): continue
                    diffs.append(row.psnr-np.interp(row.bpp,g.bpp,g.psnr))
                if diffs: out.append({'dataset':ds,'learned':v,'B':B,'conv':c.upper(),'n_img_in_range':len(diffs),'mean_learned_bpp':round(x.bpp.mean(),3),'learned_minus_conv_PSNR_at_equal_bpp':round(np.mean(diffs),2),'frac_learned_better':round(np.mean(np.array(diffs)>0),2)})
T=pd.DataFrame(out); T.to_csv(_os.path.join(_ROOT, 'results', 'revision3', 'bcp_improved_equal_bpp_vs_conventional.csv'),index=False)
print(T.to_string(index=False))
