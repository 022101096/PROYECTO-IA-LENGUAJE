"""Umbral de parecido para señas enseñadas: 4 ejemplos de señas ajenas al modelo."""
import sys, numpy as np; from pathlib import Path
R=Path(__file__).resolve().parent.parent; sys.path[:0]=[str(R)]
from src.senas import ClasificadorSenas
from src.en_vivo import huella
m=ClasificadorSenas(R/'models/senas_medicion.pt'); z=np.load(R/'data/senas_v3.npz',allow_pickle=True); d={k:z[k] for k in z}
def seg(i):
    n,a,b=d['t'][i]; return d['x'][i,a:b].astype(np.float32)
H=lambda I: np.concatenate([huella(m,[seg(i) for i in I[k:k+256]]) for k in range(0,len(I),256)])
neg=np.flatnonzero(d['parte']=='neg_prueba'); hn=H(neg); g=d['g'][neg]
voc=np.flatnonzero((d['parte']=='test')&(d['y']<327)); hv=H(np.random.default_rng(0).permutation(voc)[:2000])
pos=[];fv=[];cr=[]
for q in np.unique(g):
    i=np.flatnonzero(g==q)
    if len(i)<7: continue
    e=hn[i[:4]]; pos+=list((hn[i[4:]]@e.T).max(1)); fv.append((hv@e.T).max(1)); cr+=list((hn[g!=q]@e.T).max(1))
pos,fv,cr=map(np.array,(pos,fv,cr))
for t in np.arange(.4,.95,.05): print(round(t,2),'reconoce (otra persona)',round((pos>=t).mean(),3),'| quita señas del vocabulario',round((fv>=t).mean(),4),'| confunde ajenas',round((cr>=t).mean(),4))
