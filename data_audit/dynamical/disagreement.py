"""Frozen 100 m member disagreement on the 21 midpoint-to-midpoint 3h windows."""
import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .collect import GRID, LEADS, VARS, stamp
from .freeze import digest, write
from diagnostics.ens_pairing import ARCHIVE

PAIRS = [(i,i+lag) for lag in (1,2) for i in range(9-lag)]
K = np.arange(21)//3
ALPHA = (np.arange(21)%3+.5)/3
COEF = np.stack((ALPHA-1,1-2*ALPHA,ALPHA),axis=-1)


def transitions(speed):
    # grid, knot, member, rank; integrate over independent ties at each knot.
    matches = speed[...,None] == np.sort(speed,axis=-1)[:,:,None,:]
    prob = matches / matches.sum(-1,keepdims=True)
    return np.stack([prob[:,i].transpose(0,2,1) @ prob[:,j] / speed.shape[-1] for i,j in PAIRS],axis=1)


def deltas(speed):
    return sum(COEF[:,i,None]*speed[:,K+i] for i in range(3))


def statistics(speed, weights):
    sorted_speed = np.sort(speed,axis=-1)
    q = sorted_speed - sorted_speed.mean(-1,keepdims=True)
    variance = (q*q).mean(-1)
    cross = {pair: np.einsum("gi,gij,gj->g",q[:,pair[0]],weights[:,i],q[:,pair[1]])
             for i,pair in enumerate(PAIRS)}
    var = sum(COEF[:,i]**2*variance[:,K+i] for i in range(3))
    for i,j in ((0,1),(1,2),(0,2)):
        cov = np.stack([cross[k+i,k+j] for k in K],axis=1)
        var += 2*COEF[:,i]*COEF[:,j]*cov
    if np.min(var) < -1e-11:
        raise ValueError("Negative reference variance")
    ref = np.sqrt(np.maximum(var,0))
    result = np.stack([*(np.sqrt(variance[:,K+i]) for i in range(3)),ref],axis=-1)
    return result.transpose(1,0,2).reshape(21,-1), (deltas(speed).std(-1)-ref).T


def direct_reference(target, donors):
    # Explicit member paths. For ties integrate conditional variance as well as mean.
    q = np.sort(target,axis=-1)
    total = np.zeros((len(q),21))
    second = total.copy()
    for donor in donors:
        sorted_donor = np.sort(donor,axis=-1)
        mu = np.empty_like(target)
        cond_var = np.empty_like(target)
        for grid in range(len(q)):
            for knot in range(9):
                lo = np.searchsorted(sorted_donor[grid,knot],donor[grid,knot])
                hi = np.searchsorted(sorted_donor[grid,knot],donor[grid,knot],side="right")
                col = q[grid,knot]
                mu[grid,knot] = col[lo]
                cond_var[grid,knot] = 0
                for m in np.flatnonzero(hi-lo>1):
                    v = col[lo[m]:hi[m]]
                    mu[grid,knot,m],cond_var[grid,knot,m] = v.mean(),v.var()
        d = deltas(mu)
        total += d.mean(-1)
        second += (d*d + sum(COEF[:,i,None]**2*cond_var[:,K+i] for i in range(3))).mean(-1)
    return np.sqrt(np.maximum(second/len(donors)-(total/len(donors))**2,0)).T


def load_weather(root, split, expected):
    manifest = root/f"{split}.json"
    if digest(manifest) != expected:
        raise ValueError("Unexpected split")
    rows = json.loads(manifest.read_bytes())
    speeds = []
    for row in rows:
        path = root/row["path"]
        if digest(path) != row["sha256"]:
            raise ValueError("Joint hash mismatch")
        j = json.loads(path.read_bytes())
        day = date.fromisoformat(row["day"])
        valid = [stamp(day+timedelta(days=h//24), h%24) for h in LEADS]
        if (j["origin"] != stamp(day) or j["valid_times"] != valid or j["lead_hours"] != LEADS
                or j["variables"] != VARS or j["members"] != list(range(1,51))
                or j["grid"] != [list(pt) for pt in GRID] or j["wind_unit"] != "m s-1"
                or j["wind_axes"] != ["grid","member","lead_hours","variables"]):
            raise ValueError("Weather identity mismatch")
        w = np.asarray(j["wind"])
        if w.shape != (4,50,9,4) or not np.isfinite(w).all():
            raise ValueError("Incomplete weather")
        speeds.append(np.hypot(w[...,2],w[...,3]).transpose(0,2,1))
    return rows,np.stack(speeds)


def build(root,out):
    start = time.monotonic()
    cpu = time.process_time()
    out.mkdir(parents=True,exist_ok=False)
    summary = json.loads((ARCHIVE/"summary.json").read_bytes())
    splits = {s:summary["splits"][s]["sha256"] for s in ("train","validation")}
    train_rows,train = load_weather(root,"train",splits["train"])
    valid_rows,valid = load_weather(root,"validation",splits["validation"])
    total = sum(transitions(s) for s in train)
    annual = total/len(train)
    for axis in (-1,-2):
        np.testing.assert_allclose(annual.sum(axis),1/50,atol=1e-12,rtol=0)
    np.save(out/"annual.npy",annual)
    arrays = {}
    for split,days,rows in (("train",train,train_rows),("validation",valid,valid_rows)):
        raw = []
        for s in days:
            weights = (total-transitions(s))/(len(train)-1) if split=="train" else annual
            common,e = statistics(s,weights)
            raw.append(np.column_stack((common,e)))
        raw = np.stack(raw)
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite weather conditions")
        if split=="train":
            mean,std = raw.mean((0,1)),raw.std((0,1))
            e = raw[:,:,-4:].reshape(-1,4)
            duplicated = np.any(np.all(raw[:,:,-4:,None] == raw[:,:,:16,None].transpose(0,1,3,2),axis=(0,1)),axis=1)
            if np.any(std <= 1e-12) or duplicated.any():
                raise ValueError("Constant or duplicated columns")
            perm = np.random.default_rng(20261208).permutation(50)
            half = np.stack([(deltas(s[...,perm[:25]]).std(-1)-deltas(s[...,perm[25:]]).std(-1)).T for s in train])
            ref = raw[:,:,3:16:4].reshape(-1,4)
            stats = dict(quantiles=[0,.05,.25,.5,.75,.95,1], quantile_m_s=np.quantile(e,[0,.05,.25,.5,.75,.95,1],axis=0).tolist(),
                         std_m_s=e.std(0).tolist(), missing_fraction=0,constant_columns=0,
                         grid_correlations=np.corrcoef(e.T).tolist(),
                         corr_E_Pref=[float(np.corrcoef(e[:,g],ref[:,g])[0,1]) for g in range(4)],
                         half_panel_delta_rms_m_s=np.sqrt((half**2).mean((0,1))).tolist())
        z = (raw-mean)/std
        extra = np.zeros((len(days),24,21),np.float32)
        extra[:,:21,:16] = z[:,:,:16]
        extra[:,:21,16] = 1
        extra[:,:21,17:] = z[:,:,16:]
        arrays[split] = extra
        arrays[split+"_days"] = [r["day"] for r in rows]
    np.savez_compressed(out/"features.npz",**arrays)
    first = root/train_rows[0]["path"]
    joint = json.loads(first.read_bytes())
    source = joint["sources"][0]
    path = first.parent/source["file"]
    if digest(path) != source["sha256"]:
        raise ValueError("Raw weather hash mismatch")
    f = json.loads(path.read_bytes())["results"][0]["forecasts"][0]
    members = sorted((m for m in f["ensembleMembers"] if m["member"]!=0),key=lambda m:m["member"])
    assert [m["member"] for m in members]==list(range(1,51)) and f["initTime"]==joint["origin"] and f["validTimes"]==joint["valid_times"]
    raw_speed=np.stack([np.hypot(m["data"]["wind_u_100m"],m["data"]["wind_v_100m"]) for m in members]).T
    np.testing.assert_array_equal(train[0,0],raw_speed)
    interp=np.stack([np.interp(np.arange(24)+.5,3*np.arange(9),v) for v in raw_speed.T])
    day_sd=(interp[:,3:]-interp[:,:-3]).std(0)
    gold=direct_reference(raw_speed[None,...],train[1:,:1])[:,0]
    reconstructed=arrays["train"][0,:21,17]*std[16]+mean[16]
    np.testing.assert_allclose(reconstructed,day_sd-gold,rtol=0,atol=1e-5)
    write(out/"audit.json",dict(protocol="berry_weather_disagreement_v1", splits=splits, columns="grid-major sd0,sd1,sd2,Pref;valid;E[4]",
        mean=mean.tolist(),std=std.tolist(), stats=stats,template_sha256=digest(out/"annual.npy"),
        features_sha256=digest(out/"features.npz"),raw_trace=dict(day=train_rows[0]["day"],point=GRID[0],raw_sha256=source["sha256"],
        joint_sha256=train_rows[0]["sha256"],day_sd=day_sd.tolist(),ref_sd=gold.tolist(),max_cache_error=float(np.max(np.abs(reconstructed-day_sd+gold)))),
        cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    build(a.root,a.out)
