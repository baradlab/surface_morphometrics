"""Build tests/data/unbalanced_bilayer_profiles.npz from two Gram-negative outer-membrane
surfaces (AGA049, 1 nm/px) whose leaflets differ ~2x in density.

Usage: python make_unbalanced_bilayer_fixture.py <input_dir> <output.npz>
<input_dir> holds <surface>_pipe_vals.npy (per-triangle density profiles from
sample_density, -10..10 nm at 0.25 nm) and <surface>_pipe_xyz.npy (triangle centers)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from surface_morphometrics import _thickness_worker as tw
B, out = sys.argv[1], sys.argv[2]
x=np.arange(-10,10.0001,0.25); N=150
def avg_raw(values,dist,nbr,align):
    v=dist!=np.inf; l,nb=dist[v],nbr[v]; raw=values[nb]; ins=tw.usable_profile_rows(raw)
    raw,w=raw[ins],1/(1+l[ins]); avg=np.average(raw,weights=w,axis=0)
    if not align: return avg
    cap=int(round(2.0/0.25)); sh=np.clip(np.round(tw._xcorr_offsets_batch(raw,avg,x)/0.25).astype(int),-cap,cap)
    cols=(np.arange(raw.shape[1])[None,:]+sh[:,None])%raw.shape[1]
    return np.average(raw[np.arange(len(sh))[:,None],cols],weights=w,axis=0)
data={'x':x}
for tag,name in [('pos9','AGA049-1_Position_9_2'),('pos11','AGA049-3_Position_11')]:
    vals=np.load(f'{B}/{name}_pipe_vals.npy').astype(float); xyz=np.load(f'{B}/{name}_pipe_xyz.npy')
    ok=np.flatnonzero(tw.usable_profile_rows(vals))
    data[f'{tag}_global']=vals[ok].mean(axis=0).astype(np.float32)
    rng=np.random.default_rng(7); q=rng.choice(ok,N,replace=False)
    for R in (12,25):
        d,nb=tw.radius_neighbors(xyz,R,query_xyz=xyz[q])
        align=(R==25)  # thickness (12 nm) averages plainly; refinement (25 nm) aligns first
        prof=np.array([avg_raw(vals,d[k],nb[k],align) for k in range(N)])
        # sanity: identical to the pipeline's normalized neighborhood profile
        chk=tw.neighborhood_profile(vals,d[0],nb[0],x,align=align)
        assert np.allclose(tw.normalize_profile(prof[0]),chk)
        data[f'{tag}_r{R}']=prof.astype(np.float32)
    # Reference bilayer midpoint of the whole-surface average, fitted with the leaflet
    # gate lowered so the lopsided bilayer is fitted at all (R^2 >= 0.97 on both).
    old=tw.MIN_LEAFLET_HEIGHT_RATIO; tw.MIN_LEAFLET_HEIGHT_RATIO=0.25
    g=tw.fit_global_bilayer(tw.normalize_profile(data[f'{tag}_global'].astype(float)),x)
    tw.MIN_LEAFLET_HEIGHT_RATIO=old
    assert g.accepted and g.r2>0.95
    data[f'{tag}_midpoint']=np.float32(g.center); data[f'{tag}_thickness']=np.float32(g.thickness)
    print(tag,'midpoint',round(g.center,3),'thickness',round(g.thickness,3),'r2',round(g.r2,3))
np.savez_compressed(out,**data)
