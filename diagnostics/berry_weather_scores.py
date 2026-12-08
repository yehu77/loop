"""Score native signed-MW weather factorial. No rank rearrangement."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_audit.dynamical.freeze import digest, write
from diagnostics.berry_base import data
from diagnostics.berry_rank_screen import interval
from diagnostics.ens_pairing import ARCHIVE, means, point_scores, structure
from model import ConditionalLoopDiT, ModelConfig

CELLS=("B0","B1","L0","L1")
SEEDS=(42,43,44)


def evaluate(path, days, obs):
    with np.load(path) as f:
        if f["days"].tolist()!=days:
            raise ValueError("Validation date mismatch")
        paths=f["power_MW"].astype(np.float64)
    if paths.shape!=(364,50,24) or not np.isfinite(paths).all():
        raise ValueError("Incomplete native panel")
    return [dict(**means(point_scores(panel,target)),**structure(panel,target)) for panel,target in zip(paths,obs)]


def score(root, out, anchor):
    summary=json.loads((ARCHIVE/"summary.json").read_bytes())
    batch,days,_=data(root/"dynamical_ens_multiyear",summary,"validation")
    obs=batch["y"][:,:,0].double().numpy()
    # Score original meter precision; FP32 conversions apply only to model tensors.
    records=json.loads((root/"dynamical_ens_multiyear/validation.json").read_bytes())
    for i,r in enumerate(records):
        sample=json.loads((root/"dynamical_ens_multiyear"/r["path"]).read_bytes())
        obs[i]=[h["MW"] for h in sample["target_MW"]]
    if anchor:
        path=root/"berry_base_mw_s42/native.npz"
        expected=json.loads(Path("docs/data/berry_base_mw/run.json").read_bytes())
        if digest(path)!=expected["native_sha256"]:
            raise ValueError("BASE-42 fingerprint mismatch")
        rows=evaluate(path,days,obs)
        ref=json.loads(Path("docs/data/berry_base_mw/daily.json").read_bytes())
        for day,row in zip(days,rows):
            for k,v in row.items():
                np.testing.assert_allclose(ref[day]["BASE_native"][k],v,atol=1e-10,rtol=0)
        print("Replayed native BASE-42:",np.mean([r["inc3_crps_MW"] for r in rows]))
        return
    audit=json.loads((root/"berry_weather_features/audit.json").read_bytes())
    blocks=np.random.default_rng(702).integers(52,size=(10000,52))
    daily,groups,costs={},{},{}
    for seed in SEEDS:
        rows={d:{} for d in days}
        daily[seed]=rows
        costs[seed]={}
        for cell in CELLS:
            folder=root/"berry_weather_interaction"/f"{cell}_{seed}"
            meta=json.loads((folder/"run.json").read_bytes())
            variant="base" if cell[0]=="B" else "loop"
            on=cell[1]=="1"
            if (meta["variant"]!=variant or meta["seed"]!=seed or meta["sampling_seed"]!=2026
                    or meta["weather_switch"]!=on or meta["manifests"]!=audit["splits"]
                    or meta["feature_hash"]!=audit["features_sha256"] or meta["template_hash"]!=audit["template_sha256"]
                    or meta["weather_mean"]!=audit["mean"] or meta["weather_sd"]!=audit["std"]
                    or digest(folder/"native.npz")!=meta["native_sha256"] or digest(folder/"endpoint.pt")!=meta["checkpoint_sha256"]):
                raise ValueError("Factorial identity mismatch")
            state=torch.load(folder/"endpoint.pt",map_location="cpu",weights_only=True)
            if (state["updates"]!=3000 or state["ema_num_averaged_updates"]!=2000 or state["train_config"]["amp"]
                    or state["metadata"]["weather_switch"]!=on or state["model_config"]["weather_disagreement"]!=on):
                raise ValueError("Wrong endpoint")
            rng=[state["noise_rng"],state["data"]["order"],state["data"]["rng"],state["data"]["cursor"]]
            if cell=="B0":
                reference=rng
            else:
                for a,b in zip(rng,reference):
                    np.testing.assert_array_equal(a,b)
            params=sum(p.numel() for p in ConditionalLoopDiT(ModelConfig(**state["model_config"])).parameters())
            costs[seed][cell]=dict(**meta["cost"],parameters=params,checkpoint=meta["checkpoint_sha256"],native=meta["native_sha256"])
            for d,result in zip(days,evaluate(folder/"native.npz",days,obs)):
                rows[d][cell]=result
        for r in rows.values():
            for metric in result:
                b0,b1,l0,l1=(r[c][metric] for c in CELLS)
                for name,v in (("J",(l1-b1)-(l0-b0)),("A",l1-b1),("U",l1-l0),("B",b1-b0)):
                    r.setdefault(name,{})[metric]=v
    contrasts={}
    for metric in result:
        for cell in CELLS:
            groups.setdefault(cell,{})[metric]=[float(np.mean([r[cell][metric] for r in daily[s].values()])) for s in SEEDS]
        for key,den in (("J","B0"),("A","B1"),("U","L0"),("B","B0")):
            v=interval([[r[key][metric] for r in daily[s].values()] for s in SEEDS],blocks)
            v["percent"]=100*v["mean"]/np.mean(groups[den][metric])
            v["percent_by_seed"]=(100*np.asarray(v["per_seed"])/groups[den][metric]).tolist()
            contrasts.setdefault(key,{})[metric]=v
    j=contrasts["J"]["inc3_crps_MW"]
    passed=j["mean"]<0 and j["ci95"][1]<0 and sum(x<0 for x in j["per_seed"])>=2
    candidate=passed and all(contrasts[k]["inc3_crps_MW"]["ci95"][1]<0 for k in ("A","U"))
    tradeoff=any(contrasts[k][m]["ci95"][0]>0 for k in ("A","U") for m in ("inc1_crps_MW","crps_MW"))
    out.mkdir(parents=True,exist_ok=False)
    write(out/"daily.json",daily)
    write(out/"summary.json",dict(seeds=SEEDS,groups=groups,costs=costs,contrasts=contrasts,interaction_pass=passed,
                                  candidate_pass=candidate,scale_tradeoff=tradeoff,default_pass=candidate and not tradeoff))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--anchor",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    score(a.root,a.out,a.anchor)
