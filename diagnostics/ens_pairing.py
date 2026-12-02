"""Reconstruct three validation ensembles with one common empirical marginal."""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch

from data_audit.dynamical.freeze import digest, write
from data_audit.dynamical.spread import K, load_split
from metrics import energy_score, ensemble_crps, variogram_score

ARCHIVE = Path("docs/data/dynamical_ens_2021_2023")
GROUPS = ("IND", "HIST", "ENS")


def neighbors(x, norm, z, full=False):
    indices = []
    for start in range(0, len(z), 64):
        dist = norm[None, :] - 2 * z[start:start + 64] @ x.T
        if full:
            idx = np.argsort(dist, axis=1, kind="stable")[:, :K]
        else:
            # Only the mean is needed. Include chronological ties at the cutoff.
            cut = np.partition(dist, K-1, axis=1)[:, K-1]
            idx = []
            for row, limit in zip(dist, cut):
                smaller = np.flatnonzero(row < limit)
                tied = np.flatnonzero(row == limit)
                idx.append(np.concatenate((smaller, tied[:K-len(smaller)])))
        indices.extend(idx)
    return np.asarray(indices)


def member_inputs(wind, common):
    vectors = np.asarray(wind).reshape(4, 50, 9, 2, 2)
    speeds = np.linalg.norm(vectors, axis=-1, keepdims=True)
    knots = np.concatenate((vectors, speeds), axis=-1).transpose(1, 2, 0, 3, 4).reshape(50, 9, 24)
    mid = (np.arange(24) + .5) / 3
    left = mid.astype(int)
    w = (mid-left)[:, None]
    weather = knots[:, left] * (1-w) + knots[:, left+1] * w
    return np.concatenate((weather, np.broadcast_to(common, (50, 24, 5))), axis=-1)


def couple(values, template, day, group):
    rng = np.random.default_rng([20261202, day.toordinal(), GROUPS.index(group)])
    priority = rng.random(values.shape)
    order = np.argsort(priority, axis=0) if group == "IND" else np.lexsort((priority, template), axis=0)
    paths = np.empty_like(values)
    np.put_along_axis(paths, order, values, axis=0)
    return paths


def point_scores(paths, truth):
    ordered = np.sort(paths, axis=0)
    n = len(paths)
    crps = np.abs(ordered-truth).mean(axis=0) - (2*np.arange(n)-n+1) @ ordered / n**2
    lo, hi = np.quantile(ordered, [.05, .95], axis=0)
    return dict(crps_MW=crps, coverage90=(lo <= truth) & (truth <= hi), width90_MW=hi-lo)


def structure(paths, target):
    x = torch.from_numpy(paths)[None, :, :, None]
    y = torch.from_numpy(target)[None, :, None]
    scores = dict(ES=energy_score(x,y).item(), VS=variogram_score(x,y).item(),
                  energy_crps_MWh=ensemble_crps(x.sum(2,keepdim=True), y.sum(1,keepdim=True)).item())
    for lag in (1,3):
        scores[f"inc{lag}_crps_MW"] = ensemble_crps(x[:,:,lag:] - x[:,:,:-lag],
                                                   y[:,lag:] - y[:,:-lag]).mean().item()
    return scores


def means(scores):
    return {key: float(np.mean(v)) for key,v in scores.items()}


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    summary = json.loads((ARCHIVE / "summary.json").read_bytes())
    old = json.loads((ARCHIVE / "spread_validation.json").read_bytes())
    tx, _, ty, train_days = load_split(root, summary, "train")
    vx, _, obs, days = load_split(root, summary, "validation")
    valid = json.loads((root / "validation.json").read_bytes())
    ordinals = np.array([date.fromisoformat(d).toordinal() for d in days])
    if len(days) != 364 or not np.all(np.diff(ordinals) == 1):
        raise ValueError("Block bootstrap requires the frozen consecutive panel")
    mu, sd = tx.mean(0), tx.std(0)
    sd = np.where(sd > 1e-12, sd, 1.)
    x, z = (tx-mu)/sd, (vx-mu)/sd
    norm = (x*x).sum(1)
    idx = neighbors(x, norm, z, full=True).reshape(-1,24,K)
    values = ty[idx]
    np.savez_compressed(out / "neighbors.npz", indices=idx, power_MW=values,
                        train_days=train_days, validation_days=days)
    selected = (64*np.arange(1,51)-1)//51
    records = {}
    proxies, analogues, ensembles = [], [], []
    for i, key in enumerate(days):
        sl = slice(i*24, (i+1)*24)
        truth = obs[sl]
        ref = means(point_scores(values[i].T, truth))
        for k,v in ref.items():
            np.testing.assert_allclose(v, old["per_day"][key]["A"][k], atol=1e-10, rtol=0)
        margin = np.sort(values[i].T, axis=0)[selected]
        common = point_scores(margin, truth)
        record = dict(original64=ref, common50=means(common), scores={})
        dist = ((x.reshape(-1,24,29)[:,:,:24] - z[sl,:24])**2).sum(axis=(1,2))
        hist = np.argsort(dist, kind="stable")[:50]
        path = root / valid[i]["path"]
        joint = json.loads(path.read_bytes())
        if joint["members"] != list(range(1,51)) or digest(path) != valid[i]["sha256"]:
            raise ValueError("Member panel identity changed")
        member = member_inputs(joint["wind"], vx[sl,24:]).reshape(-1,29)
        proxy = ty[neighbors(x,norm,(member-mu)/sd)].mean(axis=1).reshape(50,24)
        proxies.append(proxy)
        analogues.append(hist)
        paths = []
        for name, template in zip(GROUPS,(None, ty.reshape(-1,24)[hist], proxy)):
            panel = couple(margin,template,date.fromisoformat(key),name)
            np.testing.assert_array_equal(np.sort(panel, axis=0), margin)
            for k,v in point_scores(panel,truth).items():
                np.testing.assert_array_equal(v, common[k])
            record["scores"][name] = structure(panel, truth)
            paths.append(panel)
        ensembles.append(paths)
        records[key] = record
    np.savez_compressed(out / "templates.npz", proxy_MW=proxies, history_day_indices=analogues,
                        scenarios_MW=ensembles, groups=GROUPS, validation_days=days)
    rows = list(records.values())
    blocks = np.random.default_rng(702).integers(52,size=(10000,52))
    result = dict(days=len(days), verified_marginal_hours=len(days)*24, marginal={}, scores={}, contrasts={})
    for name in ("original64","common50"):
        result["marginal"][name] = means({k:[r[name][k] for r in rows] for k in rows[0][name]})
    for name in GROUPS:
        result["scores"][name] = means({k:[r["scores"][name][k] for r in rows] for k in rows[0]["scores"][name]})
    for control in ("HIST","IND"):
        contrast = f"ENS_minus_{control}"
        result["contrasts"][contrast] = {}
        for metric in result["scores"]["ENS"]:
            diff = np.array([r["scores"]["ENS"][metric]-r["scores"][control][metric] for r in rows])
            for row,value in zip(rows,diff):
                row.setdefault(contrast,{})[metric] = float(value)
            boot = diff.reshape(52,7).mean(1)[blocks].mean(1)
            result["contrasts"][contrast][metric] = dict(mean=float(diff.mean()),
                ci95=np.quantile(boot,[.025,.975]).tolist(), days_lower=int((diff<0).sum()))
    write(out / "daily.json",records)
    result["fingerprints"] = {p.name:digest(p) for p in sorted(out.iterdir())}
    result["split_hashes"] = {s:summary["splits"][s]["sha256"] for s in ("train","validation")}
    write(out / "summary.json",result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root,args.output)
