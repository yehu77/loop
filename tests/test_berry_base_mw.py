import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from diffusion import LinearNoiseSchedule, ddim_step, sample_scenarios
from model import ConditionalLoopDiT, ModelConfig
from train import SyntheticBatches, TrainConfig, Trainer, WeatherScaler


class SignedMW(unittest.TestCase):
    def test_unclipped_oracle_recovers_signed_values(self):
        schedule = LinearNoiseSchedule()
        clean = torch.tensor([-4., 3.])
        noise = torch.tensor([0.5, -1.])
        x = schedule.a[400]*clean + schedule.sigma[400]*noise
        result, _ = ddim_step(x, noise, schedule, 400, 0, clip_clean=False)
        torch.testing.assert_close(clean,result)
        clipped, _ = ddim_step(x,noise,schedule,400,0)
        torch.testing.assert_close(clipped,clean.clamp(-1,1))

    def test_sampler_mw_inverse_and_negative_power(self):
        m = ConditionalLoopDiT(ModelConfig(variant="base"))
        schedule = LinearNoiseSchedule()
        eps = torch.zeros((1,1,24,1))
        eps[..., ::2, :] = -2*schedule.a[-1]
        eps[..., 1::2, :] = 3*schedule.a[-1]
        p, _ = sample_scenarios(m,schedule,torch.zeros(1,24,4),torch.zeros(1,24,4),
                                scenarios=1,sampling_steps=2,initial_noise=eps,target_mw_scale=(4.,5.))
        torch.testing.assert_close(p[..., ::2, :], torch.full((1,1,12,1),-6.))
        torch.testing.assert_close(p[..., 1::2, :], torch.full((1,1,12,1),19.))
        with self.assertRaises(ValueError):
            TrainConfig(target_mw_scale=(0.,0.))


    def test_forward_noise_receives_training_z_and_checkpoint_binds_scale(self):
        power = torch.arange(-12, 12).float().view(1,24,1)
        batch = dict(y=power, nwp=torch.zeros(1,24,4), calendar=torch.zeros(1,24,4))
        scaler = WeatherScaler.fit(batch["nwp"])
        batches = SyntheticBatches(batch, 1)
        trainer = Trainer(ModelConfig(variant="base"), TrainConfig(
            microbatch_size=1, accumulation_steps=1, target_mw_scale=(4., 5.)), scaler)
        with patch.object(trainer.schedule, "add_noise", wraps=trainer.schedule.add_noise) as add:
            trainer.train_update(batches)
            torch.testing.assert_close(add.call_args.args[0], (power-4.) / 5.)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            trainer.save(path,batches,{"data_fingerprint":"example"})
            restored, _, _ = Trainer.load(path,expected_data_fingerprint="example")
            self.assertEqual(restored.config.target_mw_scale,(4.,5.))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                Trainer.load(path,expected_data_fingerprint="other")
