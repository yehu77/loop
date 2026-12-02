"""Score saved MW trajectories and their fixed historical rearrangement."""
import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from data_audit.dynamical.freeze import digest, write
from diagnostics.ens_pairing import couple, point_scores, means, structure

PAIRING = Path("docs/data/ens_pairing_v1")
GROUPS = ("A50_HIST", "BASE_native", "BASE_HIST")


def compare(root, run, pairing):
    import torch
    torch.set_num_threads(1)
    meta = json.loads((run / "run.json").read_bytes())
    daily_ref = json.loads((PAIRING / "daily.json").read_bytes())
    fixed = json.loads((PAIRING / "summary.json").read_bytes())
    if (digest(run / "native.npz") != meta["native_sha256"] or meta["unit"] != "MW"
            or digest(pairing / "templates.npz") != fixed["fingerprints"]["templates.npz"]):
        raise ValueError("MW panel or frozen HIST provenance mismatch")
    manifests = {}
    for split in ("train","validation"):
        path = root / f"{split}.json"
        if digest(path) != fixed["split_hashes"][split] or digest(path) != meta["manifests"][split]:
            raise ValueError("Split fingerprint mismatch")
        manifests[split] = json.loads(path.read_bytes())
    days = [r["day"] for r in manifests["validation"]]
    native = np.load(run / "native.npz")
    template = np.load(pairing / "templates.npz")
    if days != native["days"].tolist() or days != template["validation_days"].tolist():
        raise ValueError("Daily identities differ")
    if native["power_MW"].shape != (364,50,24):
        raise ValueError("Native panel shape mismatch")
    targets = {}
    identities = {}
    for split, rows in manifests.items():
        powers = []
        for row in rows:
            path = root / row["path"]
            if digest(path) != row["sha256"]:
                raise ValueError("Source joint mismatch")
            joint = json.loads(path.read_bytes())
            origin = datetime.fromisoformat(row["day"]).replace(tzinfo=timezone.utc)
            if (joint["farm"] != "E_BRYBW-1" or datetime.fromisoformat(joint["origin"].replace("Z","+00:00")) != origin
                    or datetime.fromisoformat(joint["issue"].replace("Z","+00:00")) != origin + timedelta(hours=12)):
                raise ValueError("Berry farm or issue identity mismatch")
            hours = joint["target_MW"]
            if len(hours) != 24:
                raise ValueError("Expected 24 intervals")
            for h, interval in enumerate(hours,24):
                if (datetime.fromisoformat(interval["start"]) != origin+timedelta(hours=h)
                        or datetime.fromisoformat(interval["end"]) != origin+timedelta(hours=h+1)):
                    raise ValueError("Unexpected power interval")
            powers.append([interval["MW"] for interval in hours])
            if split == "validation":
                identities[row["day"]] = dict(farm=joint["farm"], origin=joint["origin"], issue=joint["issue"],
                    unit="MW", intervals=[[h["start"],h["end"]] for h in hours], sample_sha256=row["sha256"])
        targets[split] = np.array(powers)
    hist_idx = template["history_day_indices"]
    reference = template["scenarios_MW"][:,template["groups"].tolist().index("HIST")]
    samples = native["power_MW"].astype(np.float64)
    paired = np.empty_like(samples)
    daily = {}
    for i,day in enumerate(days):
        rank = targets["train"][hist_idx[i]]
        old = reference[i]
        def shuffle(values):
            return couple(np.sort(values,axis=0),rank,date.fromisoformat(day),"HIST")
        np.testing.assert_array_equal(shuffle(old),old)
        paired[i] = shuffle(samples[i])
        np.testing.assert_array_equal(np.sort(samples[i],axis=0), np.sort(paired[i],axis=0))
        obs = targets["validation"][i]
        row = {}
        for name, panel in zip(GROUPS,(old,samples[i],paired[i])):
            marginal = point_scores(panel,obs)
            row[name] = dict(**means(marginal), **structure(panel,obs))
        for k,v in daily_ref[day]["scores"]["HIST"].items():
            np.testing.assert_allclose(row["A50_HIST"][k],v,atol=1e-10,rtol=0)
        for k,v in daily_ref[day]["common50"].items():
            np.testing.assert_allclose(row["A50_HIST"][k],v,atol=1e-10,rtol=0)
        daily[day] = row
    np.savez_compressed(run / "base_hist.npz",days=days,power_MW=paired.astype(np.float32))
    blocks = np.random.default_rng(702).integers(52,size=(10000,52))
    summary = {"groups":{}, "contrasts":{}}
    metrics = list(daily[days[0]][GROUPS[0]])
    for group in GROUPS:
        summary["groups"][group] = means({k:[r[group][k] for r in daily.values()] for k in metrics})
    for a,b in ((GROUPS[1], GROUPS[0]),(GROUPS[1],GROUPS[2]),(GROUPS[2],GROUPS[0])):
        name = a+"_minus_"+b
        result = {}
        for k in metrics:
            diff = np.array([r[a][k]-r[b][k] for r in daily.values()])
            boot = diff.reshape(52,7).mean(1)[blocks].mean(1)
            result[k] = dict(mean=float(diff.mean()), ci95=np.quantile(boot,[.025,.975]).tolist())
            for r,d in zip(daily.values(),diff):
                r.setdefault(name,{})[k] = float(d)
        summary["contrasts"][name] = result
    m = summary["groups"]["BASE_native"]
    summary["advance"] = bool(m["inc3_crps_MW"] < 5.92401 and m["crps_MW"] <= 6.21020)
    summary["identical_marginal_hours"] = len(days)*24
    summary["source_hashes"] = dict(native=meta["native_sha256"], hist=digest(run / "base_hist.npz"),
                                    templates=digest(pairing / "templates.npz"))
    write(run / "identities.json",identities)
    write(run / "daily.json",daily)
    write(run / "summary.json",summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","run","pairing"):
        p.add_argument(arg,type=Path)
    args = p.parse_args()
    compare(args.root,args.run,args.pairing)
