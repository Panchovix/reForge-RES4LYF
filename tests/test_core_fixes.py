"""CPU regressions for the selective RES4LYF 1.2.3 backports."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch


class EPS:
    sigma_min = torch.tensor(0.01)
    sigma_max = torch.tensor(1.0)


def _load_core():
    # Exercise the math without bootstrapping the host or requiring PyWavelets.
    comfy = ModuleType("comfy")
    modules = {"comfy": comfy, "pywt": None}
    for name in ("samplers", "model_management", "model_sampling", "model_patcher",
                 "supported_models", "utils", "k_diffusion", "k_diffusion.sampling"):
        parent, _, attr = ("comfy." + name).rpartition(".")
        module = modules["comfy." + name] = ModuleType("comfy." + name)
        setattr(modules[parent], attr, module)
    comfy.model_management.get_torch_device = lambda: torch.device("cpu")
    comfy.samplers.SCHEDULER_NAMES = []
    comfy.model_sampling.EPS = EPS
    comfy.model_sampling.CONST = type("CONST", (), {})
    comfy.k_diffusion.sampling.BrownianTreeNoiseSampler = object
    comfy.k_diffusion.sampling.get_sigmas_karras = None
    comfy.k_diffusion.sampling.get_sigmas_polyexponential = None
    with patch.dict(sys.modules, modules):
        from res4lyf_core.beta import NOISE_GENERATOR_CLASSES, sample_rk_beta
        from res4lyf_core.beta.rk_method_beta import RK_Method_Beta
        from res4lyf_core.style_transfer import StyleWCT
        return NOISE_GENERATOR_CLASSES, sample_rk_beta, RK_Method_Beta, StyleWCT


generators, sample, RK, StyleWCT = _load_core()


class CoreFixes(unittest.TestCase):
    def test_private_noise_streams(self):
        latent = torch.zeros(2, 4, 8, 8)
        for name in ("laplacian", "studentt"):
            with self.subTest(name=name), patch.object(torch, "manual_seed", side_effect=AssertionError):
                before = torch.get_rng_state()
                stream = generators[name](x=latent, seed=42)
                first, second = stream(), stream()
                self.assertFalse(torch.equal(first, second))
                for seed, expected in ((42, first), (43, second)):
                    self.assertTrue(torch.equal(expected, generators[name](x=latent, seed=seed)()))
                    torch.testing.assert_close(expected.std(), torch.tensor(1.0))
                self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_wct_mixed_precision(self):
        style = torch.tensor([[[2., 1.], [0., 4.], [1., 1.]]], dtype=torch.float64)
        wct = StyleWCT()
        wct.set(style)
        result = wct.get(style.float())
        torch.testing.assert_close(result, style.float())

    def test_swap_uses_three_previous_denoised_values(self):
        rk = RK.__new__(RK)
        rk.rk_type = "res_2m"
        sigmas = torch.tensor([1., .8, .6, .4, .2], dtype=torch.float64)
        history = torch.tensor([[100.], [2.], [2.], [2.]], dtype=torch.float64)
        swap = dict(step=4, threshold=1e-6, type="res_3m", print=False)
        result = rk.swap_rk_type_at_step_or_threshold(
            torch.zeros_like(history[0]), history, SimpleNamespace(sigma_down=sigmas[3]),
            sigmas, 3, 3, [swap])
        self.assertEqual(result, ("res_3m", True))

    @patch.object(torch.cuda, "is_available", return_value=False)
    def test_multistep_detail_boost(self, _):
        def model(x, sigma, **kwargs):
            return x * 0.25

        inner = SimpleNamespace(device=torch.device("cpu"), model_sampling=EPS(), diffusion_model=object())
        model.inner_model = SimpleNamespace(inner_model=inner)
        for mode in ("sampler", "sampler_substep"):
            with self.subTest(mode=mode):
                result = sample(model, torch.ones(1, 4, 4, 4), torch.linspace(1., .1, 7),
                                extra_args={"model_options": {"transformer_options": {}}},
                                disable=True, noise_seed=12, rk_type="res_2m", eta=0., eta_substep=0.,
                                noise_scaling_mode="hard", noise_scaling_type=mode, noise_scaling_weight=0.5, noise_scaling_eta=0.2)
                self.assertTrue(torch.isfinite(result).all())
