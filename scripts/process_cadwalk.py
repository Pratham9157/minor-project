"""Process CAD WALK trials -> compact npz (canonical maps + features). Usage: process_cadwalk.py <root> <group> <out.npz> [limit]"""
import sys, os, json, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from footcore.datasets.cadwalk import list_trials, process_trial

def work(t):
    try:
        step, flat = process_trial(t)
    except Exception as e:
        return t, None, f"{type(e).__name__}: {e}"
    if step is None:
        return t, None, flat
    return t, dict(peak=step.peak.astype(np.float16), pti=step.pti.astype(np.float16), contact=step.contact.astype(np.float16),
                   video=step.video.astype(np.float16), mask=step.mask, side_geom=step.side_geometry or '?',
                   medconf=step.medial_confidence, cross=step.qc['chirality_cross'], flat=flat), None

if __name__ == '__main__':
    root, group, out = sys.argv[1:4]
    lim = int(sys.argv[4]) if len(sys.argv) > 4 else None
    trials = list_trials(root, group)[:lim]
    t0 = time.time(); res = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        for r in ex.map(work, trials, chunksize=8):
            res.append(r)
    ok = [(t, d) for t, d, e in res if d is not None]
    errs = [(t['path'], e) for t, d, e in res if d is None]
    print(f'{len(ok)}/{len(trials)} ok in {time.time()-t0:.0f}s; errors: {len(errs)}', errs[:5])
    keys = sorted(set().union(*[d['flat'].keys() for _, d in ok]))
    np.savez_compressed(out,
        peak=np.stack([d['peak'] for _, d in ok]), pti=np.stack([d['pti'] for _, d in ok]),
        contact=np.stack([d['contact'] for _, d in ok]), video=np.stack([d['video'] for _, d in ok]),
        mask=np.stack([d['mask'] for _, d in ok]),
        subject=np.array([t['subject'] for t, _ in ok]), side=np.array([t['side'] for t, _ in ok]),
        trial=np.array([t['trial'] for t, _ in ok]), group=np.array([t['group'] for t, _ in ok]),
        side_geom=np.array([d['side_geom'] for _, d in ok]), medconf=np.array([d['medconf'] for _, d in ok]),
        cross=np.array([d['cross'] for _, d in ok]),
        feat_names=np.array(keys), feats=np.array([[d['flat'].get(k, np.nan) for k in keys] for _, d in ok], dtype=np.float32))
    print('saved', out)
