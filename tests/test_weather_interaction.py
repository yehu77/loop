import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from data_audit.dynamical.disagreement import deltas, direct_reference, statistics, transitions, load_weather
from data_audit.dynamical.freeze import digest
from model import ModelConfig
from train import TrainConfig, Trainer, SyntheticBatches, WeatherScaler


class WeatherRanks(unittest.TestCase):
    def test_ties_and_leave_one_out(self):
        rng = np.random.default_rng(123)
        donors = rng.integers(0,5,(11,4,9,50)).astype(float)
        target = rng.normal(size=(4,9,50))
        all_weights = sum(map(transitions,donors))
        weights = (all_weights-transitions(donors[0]))/10
        for axis in (-1,-2):
            np.testing.assert_allclose(weights.sum(axis),1/50)
        common,e = statistics(target,weights)
        np.testing.assert_allclose(common[:,3::4],direct_reference(target,donors[1:]),atol=1e-12)
        perm = rng.permutation(50)
        np.testing.assert_allclose(transitions(donors[0]),transitions(donors[0][...,perm]))
        np.testing.assert_allclose(e,statistics(target[...,perm],weights)[1],atol=1e-12)
        np.testing.assert_array_equal(statistics(np.ones_like(target),weights)[1],0)

    def test_explicit_rank_paths_keep_marginals_and_windows(self):
        rng = np.random.default_rng(951)
        target = rng.normal(size=(1,9,50))
        diffs, weights = [], []
        for _ in range(11):
            ranks = rng.random(target.shape).argsort(-1)
            path = np.take_along_axis(np.sort(target),ranks,axis=-1)
            np.testing.assert_array_equal(np.sort(path),np.sort(target))
            hourly = np.stack([np.interp(np.arange(24)+.5,3*np.arange(9),v) for v in path[0].T])
            d = hourly[:,3:]-hourly[:,:-3]
            np.testing.assert_allclose(d.T,deltas(path)[0],atol=1e-14)
            diffs.append(d)
            weights.append(transitions(ranks))
        common,_=statistics(target,np.mean(weights,axis=0))
        np.testing.assert_allclose(common[:,3],np.vstack(diffs).std(0))

    def test_weather_reader_ignores_changed_validation_power(self):
        root=Path("outputs/dynamical_ens_multiyear")
        if not (root/"validation.json").exists():
            self.skipTest("Uses a locally frozen Berry joint")
        row=json.loads((root/"validation.json").read_bytes())[0]
        joint=json.loads((root/row["path"]).read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            path=directory/"joint.json"
            manifest=directory/"validation.json"
            observed=[]
            for replacement in (-10000,20000):
                for h in joint["target_MW"]:
                    h["MW"]=replacement
                path.write_text(json.dumps(joint))
                manifest.write_text(json.dumps([dict(day=row["day"],path=path.name,sha256=digest(path))]))
                observed.append(load_weather(directory,"validation",digest(manifest))[1])
            np.testing.assert_array_equal(*observed)

    def test_persistence_and_reversal(self):
        x=np.array([2.,2.,-2.,-2.])
        y=np.array([2.,-2.,2.,-2.])
        for sign,expected in ((1,0),(-1,2)):
            path=np.zeros((1,9,4))
            path[0,:3]=[x,y,sign*x]
            np.testing.assert_allclose(np.diff(path[0,:3],axis=0).std(-1),np.sqrt(8))
            self.assertEqual(deltas(path)[0,1].std(),expected)


class Frontend(unittest.TestCase):
    def test_init_switch_gradient_resume(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        batch = dict(nwp=torch.randn(4,24,46),calendar=torch.randn(4,24,4),y=torch.randn(4,24,1))
        cfg=TrainConfig(seed=42,microbatch_size=2,accumulation_steps=1,training_protocol_version=2,
                        ema_start_update=2,target_mw_scale=(0.,1.))
        scaler=WeatherScaler(torch.zeros(46),torch.ones(46))
        legacy=Trainer(ModelConfig(variant="base",nwp_features=25),cfg,scaler,device).model
        nwp=batch["nwp"].to(device)
        cal=batch["calendar"].to(device)
        ordinary=legacy.encode_condition(nwp[:,:,:25],cal)
        for variant in ("base","loop"):
            for switch in (False,True):
                trainer=Trainer(ModelConfig(variant=variant,nwp_features=46,weather_disagreement=switch),cfg,scaler,device)
                self.assertEqual(sum(p.numel() for p in trainer.model.parameters()),210753)
                for name,p in legacy.named_parameters():
                    self.assertTrue(torch.equal(p,dict(trainer.model.named_parameters())[name]))
                self.assertTrue(torch.equal(ordinary,trainer.model.encode_condition(nwp,cal)))
                batches=SyntheticBatches(batch,2,42)
                for _ in range(4):
                    trainer.train_update(batches)
                self.assertGreater(trainer.model.window_conditions.weight.grad.abs().max().item(),0)
                self.assertEqual(trainer.model.member_departure.weight.grad.abs().max().item()>0,switch)
                changed=nwp.clone()
                changed[:,:,-4:]+=3.
                self.assertEqual(torch.equal(trainer.model.encode_condition(changed,cal),
                                            trainer.model.encode_condition(nwp,cal)),not switch)
                with tempfile.TemporaryDirectory() as tmp:
                    path=Path(tmp)/"checkpoint.pt"
                    trainer.save(path,batches,{"data_fingerprint":"smoke"})
                    trainer.train_update(batches)
                    loaded,pos,_=Trainer.load(path,device,expected_data_fingerprint="smoke",expected_variant=variant)
                    batches.load_state_dict(pos)
                    loaded.train_update(batches)
                    for a,b in zip(trainer.ema.parameters(),loaded.ema.parameters()):
                        self.assertTrue(torch.equal(a,b))
                    for a,b in zip(trainer.model.parameters(),loaded.model.parameters()):
                        self.assertTrue(torch.equal(a,b))
