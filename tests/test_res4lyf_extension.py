import os
import sys
import tempfile
import types
from unittest import mock

import gradio as gr
import torch

EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFORGE_ROOT = os.environ.get("REFORGE_ROOT", "/run/media/pancho/MX500/cosas_linux/sd/reforge-dev")


def _bootstrap_cpu(data_dir: str) -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    for p in (REFORGE_ROOT, EXT_ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data_dir]
    from modules_forge import bootstrap

    bootstrap.initialize()
    from modules import shared_init

    shared_init.initialize()
    import modules.processing  # noqa: F401


def _make_native_toy_unet(*, flow: bool = True, channels: int = 4):
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models

    class ToyDiff(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(0.05))

        def forward(self, x, t, **kwargs):
            return x * self.p

    model_type = comfy.model_base.ModelType.FLOW if flow else comfy.model_base.ModelType.EPS
    model = comfy.model_base.BaseModel(
        comfy.supported_models.SD15({"disable_unet_model_creation": True}),
        model_type,
        device=torch.device("cpu"),
    )
    model.diffusion_model = ToyDiff()
    return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))


def _make_classic_toy_cfg_denoiser():
    import comfy.latent_formats
    import comfy.model_patcher
    import comfy.model_sampling
    from modules import sd_samplers_common
    from modules.sd_samplers_kdiffusion import CFGDenoiserKDiffusion
    from modules_forge.forge_model import ForgeModel
    from modules_forge.sampling_link import CompVisDenoiser

    class ToySDDiff(torch.nn.Module):
        def forward(self, x, t, context=None, y=None, **kwargs):
            return x * 0.05

    class ToySDModel(ForgeModel):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")
            self.dtype = torch.float32
            self.parameterization = "eps"
            self.is_sd1 = True
            self.is_sd2 = self.is_sdxl = self.is_sd3 = self.is_sdxl_inpaint = self.is_ssd = False
            self.model.diffusion_model = ToySDDiff()
            self.model.conditioning_key = "crossattn"
            self.latent_format = comfy.latent_formats.SD15()
            class _DiscEPS(comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.EPS):
                pass

            ms = _DiscEPS()
            self.alphas_cumprod = (1.0 / (ms.sigmas ** 2 + 1.0)).clone()
            self.model_config = types.SimpleNamespace(sampling_settings={}, memory_usage_factor=1.0)

            inner = self
            wrapper_model = types.SimpleNamespace(
                diffusion_model=self.model.diffusion_model,
                latent_format=self.latent_format,
                model_sampling=ms,
                model_config=self.model_config,
                memory_usage_factor=1.0,
                model_dtype=lambda: torch.float32,
                memory_required=lambda *a, **kw: 0,
                apply_model=inner.apply_model,
            )
            unet = types.SimpleNamespace(
                model=wrapper_model,
                load_device=torch.device("cpu"),
                get_model_object=lambda name: ms if name == "model_sampling" else None,
            )
            self.forge_objects = types.SimpleNamespace(unet=unet)

        def apply_model(self, x, t, cond, **kwargs):
            return x * 0.05

    sd_model = ToySDModel()
    denoiser = CompVisDenoiser(sd_model, quantize=False, device=torch.device("cpu"))
    cb_steps = []

    class DummySampler:
        def __init__(self):
            self.steps = 3
            self.stop_at = None
            self.s_min_uncond = 0.0
            self.sampler_extra_args = {
                "cond": [torch.zeros(1, 77, 768)],
                "uncond": [torch.zeros(1, 77, 768)],
                "cond_scale": 5.0,
                "s_min_uncond": 0.0,
                "image_cond": None,
            }
            self.p = types.SimpleNamespace(scripts=None, seeds=[12345])

        def callback_state(self, d):
            cb_steps.append((d["i"], "sigma_hat" in d, d.get("final", False)))
            if False:
                raise sd_samplers_common.InterruptedException

    dummy_sampler = DummySampler()
    cfg_denoiser = CFGDenoiserKDiffusion(dummy_sampler)
    cfg_denoiser.model_wrap = denoiser
    cfg_denoiser.steps = 3
    cfg_denoiser.total_steps = 3
    cfg_denoiser.p = dummy_sampler.p

    def _call_cfg(x, sigma, uncond=None, cond=None, cond_scale=5.0, s_min_uncond=0.0, image_cond=None, **kwargs):
        if kwargs:
            raise AssertionError(f"Unexpected Comfy kwargs reached classic denoiser: {list(kwargs.keys())}")
        return denoiser(x, sigma, cond=cond)

    cfg_denoiser.forward = _call_cfg
    return cfg_denoiser, dummy_sampler, cb_steps


def test_isolation_and_pywt_fallback():
    import comfy.model_sampling

    orig_shift = comfy.model_sampling.time_snr_shift
    from res4lyf_core import helper, latents, sigmas
    from res4lyf_core.beta import noise_classes

    assert comfy.model_sampling.time_snr_shift is orig_shift
    bad = [m for m in sys.modules if m in {"server", "nodes", "folder_paths", "latent_preview"} or m.startswith("comfy_api")]
    assert not bad, f"Unexpected ComfyUI imports: {bad}"

    # Verify WaveletNoiseGenerator works cleanly when pywt is installed and raises helpful RuntimeError if pywt is None
    x_dummy = torch.zeros(1, 4, 8, 8, dtype=torch.float32)
    wng = noise_classes.WaveletNoiseGenerator(x=x_dummy, seed=7)
    out = wng.generate()
    assert out.shape == (1, 4, 8, 8) and torch.isfinite(out).all()

    with mock.patch.object(noise_classes, "pywt", None):
        gng = noise_classes.GaussianNoiseGenerator(x=x_dummy, seed=7)
        assert torch.isfinite(gng.generate()).all()
        try:
            wng.generate()
            raise AssertionError("Expected RuntimeError when pywt is None")
        except RuntimeError as exc:
            assert "PyWavelets" in str(exc)


def test_registration_curated_and_full():
    import comfy.k_diffusion.sampling as k_sampling
    import comfy.samplers as comfy_samplers
    from modules import sd_samplers, sd_schedulers
    from modules_forge import native_pipeline, schedulers_extra
    import res4lyf_adapter

    base_samplers = set(comfy_samplers.SAMPLER_NAMES)
    base_scheds = set(comfy_samplers.SCHEDULER_HANDLERS.keys())

    # 1. Curated default
    n_samp, n_sched = res4lyf_adapter.sync_registrations(show_all_samplers=False, show_all_schedulers=False)
    cur_s, rem_s, tot_s = res4lyf_adapter.get_sampler_counts()
    cur_sch, rem_sch, tot_sch = res4lyf_adapter.get_scheduler_counts()
    assert (n_samp, n_sched) == (cur_s, cur_sch) == (18, 5)
    assert "res_2s" in comfy_samplers.SAMPLER_NAMES
    assert "RES 2S" in sd_samplers.all_samplers_map
    assert "RES 4S Krogstad" in native_pipeline.samplers()
    assert "bong_tangent" in comfy_samplers.SCHEDULER_HANDLERS
    assert "bong_tangent" in schedulers_extra.SCHEDULER_HANDLERS
    assert "Bong Tangent" in native_pipeline.schedulers()
    assert not any(name.startswith("RES4LYF:") for name in sd_samplers.all_samplers_map)
    assert not any(s.label.startswith("RES4LYF:") for s in sd_schedulers.schedulers)
    # Zero collision with built-in names
    assert base_samplers.isdisjoint({s["comfy_id"] for s in res4lyf_adapter._CURATED_SAMPLER_SPECS})
    assert base_scheds.isdisjoint({s["name"] for s in res4lyf_adapter._CURATED_SCHEDULER_SPECS})

    # 2. Full unlock
    n_samp2, n_sched2 = res4lyf_adapter.sync_registrations(show_all_samplers=True, show_all_schedulers=True)
    assert (n_samp2, n_sched2) == (tot_s, tot_sch)
    assert n_samp2 >= 120 and n_sched2 >= 22
    assert "RES4LYF: exponential/etdrk4_4s" in native_pipeline.samplers()
    assert "RES4LYF: Sigmoid Logistic" in native_pipeline.schedulers()
    assert hasattr(k_sampling, "sample_res4lyf_exponential_etdrk4_4s")

    # 3. Toggle back OFF removes extended entries while keeping curated & core intact
    n_samp3, n_sched3 = res4lyf_adapter.sync_registrations(show_all_samplers=False, show_all_schedulers=False)
    assert (n_samp3, n_sched3) == (18, 5)
    assert "RES4LYF: exponential/etdrk4_4s" not in sd_samplers.all_samplers_map
    assert "RES4LYF: Sigmoid Logistic" not in sd_schedulers.schedulers_map
    assert "euler" in comfy_samplers.SAMPLER_NAMES


def test_all_schedulers_flow_discrete_edm():
    import comfy.model_sampling
    import comfy.samplers
    import res4lyf_adapter

    res4lyf_adapter.sync_registrations(show_all_samplers=False, show_all_schedulers=True)
    flow_ms = comfy.model_sampling.ModelSamplingDiscreteFlow()
    disc_ms = comfy.model_sampling.ModelSamplingDiscrete()
    edm_ms = comfy.model_sampling.ModelSamplingContinuousEDM()

    all_scheds = list(res4lyf_adapter._CURATED_SCHEDULER_SPECS) + list(res4lyf_adapter._EXTENDED_SCHEDULER_SPECS)
    for spec in all_scheds:
        handler = comfy.samplers.SCHEDULER_HANDLERS[spec["name"]].handler
        for ms in (flow_ms, disc_ms, edm_ms):
            for steps in (1, 2, 5, 20):
                sigmas = handler(ms, steps)
                if "beta" in spec["name"]:
                    assert 2 <= sigmas.shape[0] <= steps + 1, f"{spec['name']} steps={steps} shape={sigmas.shape}"
                else:
                    assert sigmas.shape == (steps + 1,), f"{spec['name']} steps={steps} shape={sigmas.shape}"
                assert torch.isfinite(sigmas).all(), f"{spec['name']} produced non-finite values"
                assert float(sigmas[-1]) == 0.0, f"{spec['name']} did not end with 0.0"
                assert bool((sigmas[:-1] >= sigmas[1:]).all()), f"{spec['name']} not monotonically non-increasing: {sigmas}"
                assert float(sigmas[0]) <= float(ms.sigma_max) * 1.001 + 1e-4

    res4lyf_adapter.sync_registrations(show_all_samplers=False, show_all_schedulers=False)


def test_native_and_classic_sampling_cpu():
    import comfy.samplers
    from modules_forge import sampling_host
    import res4lyf_adapter

    res4lyf_adapter.sync_registrations(show_all_samplers=True, show_all_schedulers=True)

    # Native 4D image sampling across curated, extended, ODE/SDE, noise generators, and curated schedulers
    unet_flow = _make_native_toy_unet(flow=True)
    latent4 = torch.zeros([1, 4, 8, 8])
    for samp_id in ("res_2s", "res_2m", "res_3s", "res_2s_ode", "deis_2m", "res_4s_krogstad", "res4lyf_exponential_etdrk4_4s", "res4lyf_linear_ralston_2s", "res4lyf_fully_implicit_gauss_legendre_2s"):
        out = sampling_host.sample_native(
            unet_flow, [], [], latent4, seed=42, sampler=samp_id, steps=3, scheduler="bong_tangent", cfg=1.0
        )
        assert out.shape == (1, 4, 8, 8) and torch.isfinite(out).all(), f"Native 4D failed for {samp_id}"

    for sched in ("bong_tangent", "beta57", "simple_exponential", "tan", "tan_2stage"):
        out = sampling_host.sample_native(
            unet_flow, [], [], latent4, seed=42, sampler="res_2s", steps=4, scheduler=sched, cfg=1.0
        )
        assert out.shape == (1, 4, 8, 8) and torch.isfinite(out).all(), f"Scheduler failed: {sched}"

    # Native 5D video tensor
    import comfy.latent_formats
    unet_vid = _make_native_toy_unet(flow=True)
    unet_vid.model.latent_format = comfy.latent_formats.Wan21()
    latent5 = torch.zeros([1, 16, 2, 8, 8])
    out5 = sampling_host.sample_native(
        unet_vid, [], [], latent5, seed=7, sampler="res_2m", steps=3, scheduler="simple", cfg=1.0
    )
    assert out5.shape == (1, 16, 2, 8, 8) and torch.isfinite(out5).all()

    # Noise types + ETA override divergence test on native path
    sigmas = comfy.samplers.calculate_sigmas(unet_flow.get_model_object("model_sampling"), "bong_tangent", 4)
    sample_fn = comfy.samplers.sampler_object("res_2s").sampler_function

    outs = {}
    for eta_val, noise_t in ((0.0, "gaussian"), (0.8, "gaussian"), (0.8, "brownian"), (0.8, "fractal"), (0.8, "perlin"), (0.8, "studentt"), (0.8, "wavelet")):
        res4lyf_adapter.set_active_options({"override_options": True, "eta": eta_val, "eta_substep": eta_val, "noise_sampler_type": noise_t, "noise_sampler_type_substep": noise_t, "noise_seed": 99})
        try:
            outs[(eta_val, noise_t)] = sampling_host.sample_native(
                unet_flow, [], [], latent4, seed=99, sampler="res_2s", steps=4, sigmas=sigmas.clone(), cfg=1.0
            )
            assert torch.isfinite(outs[(eta_val, noise_t)]).all()
        finally:
            res4lyf_adapter.clear_active_options()
    assert not torch.allclose(outs[(0.0, "gaussian")], outs[(0.8, "gaussian")]), "ETA override did not alter SDE output"

    # Classic A1111 pipeline test (_ClassicModelAdapter)
    cfg_denoiser, dummy_sampler, cb_steps = _make_classic_toy_cfg_denoiser()
    disc_sigmas = res4lyf_adapter._CURATED_SCHEDULER_SPECS[0]["handler"](
        cfg_denoiser.inner_model.inner_model.forge_objects.unet.get_model_object("model_sampling"), 3
    )
    for cid in ("res_2s", "res_2m", "res_2s_ode", "deis_2m"):
        cb_steps.clear()
        s_fn = getattr(sys.modules["comfy.k_diffusion.sampling"], f"sample_{cid}")
        x_in = torch.randn(1, 4, 8, 8)
        out_classic = s_fn(
            cfg_denoiser,
            x_in.clone(),
            sigmas=disc_sigmas.clone(),
            extra_args=dummy_sampler.sampler_extra_args,
            callback=dummy_sampler.callback_state,
            disable=True,
        )
        assert out_classic.shape == x_in.shape and torch.isfinite(out_classic).all()
        assert len(cb_steps) == 3, f"Expected 3 callbacks without final overshoot for {cid}, got {len(cb_steps)}: {cb_steps}"
        assert all(has_hat and not is_final for _, has_hat, is_final in cb_steps)

    # Confirm explicit `sigmas` parameter exists for KDiffusionSampler._build_kdiffusion_kwargs
    import inspect
    assert "sigmas" in inspect.signature(sample_fn).parameters

    res4lyf_adapter.sync_registrations(show_all_samplers=False, show_all_schedulers=False)


def test_script_ui_and_lifecycle():
    from scripts.res4lyf_ext import RES4LYFScript
    import res4lyf_adapter

    assert RES4LYFScript.media_tabs == ("video", "audio")
    script = RES4LYFScript()
    assert script.title() == "RES4LYF"
    with gr.Blocks(analytics_enabled=False):
        controls = script.ui(False)
    assert len(controls) == 14
    assert len(script.infotext_fields) == 14
    assert len(script.paste_field_names) == 14

    p = types.SimpleNamespace(extra_generation_params={})
    # When override is False, active options stay cleared and extra_generation_params stays clean
    script.before_process(p)
    script.process_before_every_sampling(p, False, 0.5, 0.5, 1.0, 1.0, "gaussian", "hard", "gaussian", "hard", 0.0, 0, "predictor-corrector", True, "")
    assert res4lyf_adapter.get_active_options() is None
    assert p.extra_generation_params == {}

    # When override is True, active options populate and infotext is recorded, then cleared in postprocess
    script.process_before_every_sampling(p, True, 0.75, 0.25, 1.05, 1.0, "brownian", "soft", "gaussian", "hard", 0.1, 2, "bongmath", False, "default_dtype=float32")
    active = res4lyf_adapter.get_active_options()
    assert active is not None and active["eta"] == 0.75 and active["noise_sampler_type"] == "brownian"
    assert p.extra_generation_params["RES4LYF Override"] is True
    assert p.extra_generation_params["RES4LYF ETA"] == 0.75
    assert p.extra_generation_params["RES4LYF Extra Options"] == "default_dtype=float32"

    script.postprocess(p, None)
    assert res4lyf_adapter.get_active_options() is None


def main() -> int:
    with tempfile.TemporaryDirectory() as data_dir:
        _bootstrap_cpu(data_dir)
        test_isolation_and_pywt_fallback()
        test_registration_curated_and_full()
        test_all_schedulers_flow_discrete_edm()
        test_native_and_classic_sampling_cpu()
        test_script_ui_and_lifecycle()
    print("test_res4lyf_extension: ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
