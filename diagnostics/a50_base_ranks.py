"""Post-hoc rank transfer on the frozen 2022 Berry Burn validation panel."""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch

from data_audit.dynamical.freeze import digest, write
from diagnostics.ens_pairing import means, point_scores, structure

ARCHIVE = Path("docs/data/berry_base_mw")
GROUPS = ("A50_HIST", "A50_BASE", "BASE_HIST", "BASE_native")


def transfer(marginal, native, day):
    if marginal.shape != (50, 24) or native.shape != marginal.shape:
        raise ValueError("Expected scenario × UTC hour panels")
    priorities = np.random.Generator(np.random.PCG64([20261203, day.toordinal()])).random(native.shape)
    order = np.lexsort((priorities, native), axis=0)
    ranked = np.sort(native, axis=0)
    restored = np.empty_like(native)
    np.put_along_axis(restored, order, ranked, axis=0)
    np.testing.assert_array_equal(restored, native)
    values = np.sort(marginal, axis=0)
    panel = np.empty_like(values)
    np.put_along_axis(panel, order, values, axis=0)
    np.testing.assert_array_equal(np.sort(panel, axis=0), values)
    tied_hours = np.any(ranked[1:] == ranked[:-1], axis=0).sum()
    return panel, int(tied_hours)


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((ARCHIVE / "run.json").read_bytes())
    old = json.loads((ARCHIVE / "daily.json").read_bytes())
    source = json.loads((ARCHIVE / "summary.json").read_bytes())["source_hashes"]
    manifest = root / "dynamical_ens_multiyear/validation.json"
    native = root / "berry_base_mw_s42/native.npz"
    hist = root / "ens_pairing_v1/templates.npz"
    hashes = {p.name: digest(p) for p in (manifest, native, hist)}
    if hashes != {"validation.json": meta["manifests"]["validation"], "native.npz": source["native"],
                  "templates.npz": source["templates"]} or meta["unit"] != "MW":
        raise ValueError("Frozen input identity mismatch")
    rows = json.loads(manifest.read_bytes())
    days = [r["day"] for r in rows]
    np.testing.assert_array_equal(np.diff([date.fromisoformat(d).toordinal() for d in days]), 1)
    with np.load(native) as n, np.load(hist) as h:
        if days != n["days"].tolist() or days != h["validation_days"].tolist() or days != sorted(old):
            raise ValueError("Validation dates differ")
        base = n["power_MW"]
        a50 = h["scenarios_MW"][:, h["groups"].tolist().index("HIST")]
    if a50.shape != (364,50,24) or base.shape != a50.shape:
        raise ValueError("Expected 364 days, 50 scenarios, 24 hourly intervals")
    daily = {}
    scenarios = []
    ties = 0
    for i, row in enumerate(rows):
        key = row["day"]
        joint_path = manifest.parent / row["path"]
        if digest(joint_path) != row["sha256"]:
            raise ValueError("Validation target fingerprint mismatch")
        joint = json.loads(joint_path.read_bytes())
        if joint["origin"] != key+"T00:00:00Z" or joint["farm"] != "E_BRYBW-1":
            raise ValueError("Power target identity mismatch")
        target = np.array([h["MW"] for h in joint["target_MW"]])
        panel, tied = transfer(a50[i], base[i], date.fromisoformat(key))
        scenarios.append(panel)
        ties += tied
        marginal = point_scores(panel, target)
        for k,v in point_scores(a50[i], target).items():
            np.testing.assert_array_equal(marginal[k], v)
        scores = dict(**means(marginal), **structure(panel, target))
        daily[key] = {g: old[key][g] for g in GROUPS if g != "A50_BASE"}
        daily[key]["A50_BASE"] = scores
    blocks = np.random.default_rng(702).integers(52, size=(10000,52))
    summary = dict(post_hoc=True, groups={}, contrasts={}, ties_hours=ties,
                   exact_marginal_hours=len(days)*24, source_sha256=hashes)
    for g in GROUPS:
        summary["groups"][g] = means({k:[r[g][k] for r in daily.values()] for k in scores})
    for metric in scores:
        for r in daily.values():
            a = r["A50_BASE"][metric] - r["A50_HIST"][metric]
            b = r["BASE_native"][metric] - r["BASE_HIST"][metric]
            for name, v in (("effect_A50",a), ("effect_BASE",b), ("interaction",a-b)):
                r.setdefault(name,{})[metric] = v
        for name in ("effect_A50","effect_BASE","interaction"):
            v = np.array([r[name][metric] for r in daily.values()])
            boots = v.reshape(52,7).mean(1)[blocks].mean(1)
            summary["contrasts"].setdefault(name,{})[metric] = dict(
                mean=float(v.mean()), ci95=np.quantile(boots,[.025,.975]).tolist(),
                days_lower=int((v<0).sum()))
    np.savez_compressed(out / "scenarios.npz",days=days,power_MW=scenarios)
    summary["scenario_sha256"] = digest(out / "scenarios.npz")
    write(out / "daily.json",daily)
    write(out / "summary.json",summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.root,args.output)
