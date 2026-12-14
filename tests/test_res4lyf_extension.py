import os
import sys
import tempfile
import types
from unittest import mock

import gradio as gr
import torch

EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _discover_reforge_root() -> str:
    env_root = os.environ.get("REFORGE_ROOT")
    if env_root:
        return env_root
    parent_two = os.path.abspath(os.path.join(EXT_ROOT, "..", ".."))
    for cand in (
        parent_two,
        os.path.join(parent_two, "achange"),
        os.path.join(parent_two, "reforge-dev"),
        os.path.join(parent_two, "stable-diffusion-webui-reforge"),
    ):
        if os.path.isdir(os.path.join(cand, "modules_forge")):
            return cand
    return parent_two


REFORGE_ROOT = _discover_reforge_root()
_BOOTSTRAPPED = False
_MODULE_TMPDIR = None


def _bootstrap_cpu(data_dir: str) -> None:
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    for p in (REFORGE_ROOT, EXT_ROOT):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    saved_argv = list(sys.argv)
    try:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data_dir]
        from modules_forge import bootstrap

        bootstrap.initialize()
        from modules import shared_init

        shared_init.initialize()
        import modules.processing  # noqa: F401
    finally:
        sys.argv = saved_argv
    _BOOTSTRAPPED = True


def setup_module(_module=None) -> None:
    global _MODULE_TMPDIR
    if not _BOOTSTRAPPED:
        _MODULE_TMPDIR = tempfile.TemporaryDirectory()
        _bootstrap_cpu(_MODULE_TMPDIR.name)


def teardown_module(_module=None) -> None:
    global _MODULE_TMPDIR
    if _MODULE_TMPDIR is not None:
        _MODULE_TMPDIR.cleanup()
        _MODULE_TMPDIR = None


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

    # Verify WaveletNoiseGenerator works cleanly when pywt is installed (or stubbed) and raises helpful RuntimeError if pywt is None
    x_dummy = torch.zeros(1, 4, 8, 8, dtype=torch.float32)
    wng = noise_classes.WaveletNoiseGenerator(x=x_dummy, seed=7)
    if noise_classes.pywt is not None:
        out = wng.generate()
        assert out.shape == (1, 4, 8, 8) and torch.isfinite(out).all()
    else:
        fake_pywt = types.SimpleNamespace(
            wavedecn=lambda arr, **kw: [arr],
            waverecn=lambda coeffs, **kw: coeffs[0].numpy(),
        )
        with mock.patch.object(noise_classes, "pywt", fake_pywt):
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

    from res4lyf_core.beta import noise_classes

    outs = {}
    noise_cases = [(0.0, "gaussian"), (0.8, "gaussian"), (0.8, "brownian"), (0.8, "fractal"), (0.8, "perlin"), (0.8, "studentt")]
    if noise_classes.pywt is not None:
        noise_cases.append((0.8, "wavelet"))
    for eta_val, noise_t in noise_cases:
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


def test_batch_per_row_seed_invariance():
    import comfy.samplers
    import res4lyf_adapter
    from res4lyf_core.beta import NOISE_GENERATOR_CLASSES, BatchedNoiseGenerator, PackedNoiseGenerator, sample_rk_beta

    res4lyf_adapter.sync_registrations(show_all_samplers=False, show_all_schedulers=False)
    try:
        # 1. Classic pipeline per-row seed invariance for RES 2M, RES 2S, DEIS 2M
        #    via BOTH extra_args["row_seeds"] = [100, 101] AND model.sampler.p.seeds = [100, 101]
        cfg_denoiser, dummy_sampler, _ = _make_classic_toy_cfg_denoiser()
        disc_sigmas = res4lyf_adapter._CURATED_SCHEDULER_SPECS[0]["handler"](
            cfg_denoiser.inner_model.inner_model.forge_objects.unet.get_model_object("model_sampling"), 4
        )
        x_100 = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(100))
        x_101 = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(101))
        x_b2 = torch.cat([x_100, x_101], dim=0)

        for cid in ("res_2m", "res_2s", "deis_2m"):
            s_fn = getattr(sys.modules["comfy.k_diffusion.sampling"], f"sample_{cid}")
            base_extra = dict(dummy_sampler.sampler_extra_args)

            dummy_sampler.p.seeds = [100]
            out_100 = s_fn(
                cfg_denoiser,
                x_100.clone(),
                sigmas=disc_sigmas.clone(),
                extra_args={**base_extra, "seed": 100},
                disable=True,
            )
            dummy_sampler.p.seeds = [101]
            out_101 = s_fn(
                cfg_denoiser,
                x_101.clone(),
                sigmas=disc_sigmas.clone(),
                extra_args={**base_extra, "seed": 101},
                disable=True,
            )
            assert not torch.allclose(out_100, out_101), f"{cid}: seeds 100 and 101 unexpectedly produced identical outputs"

            # 1a. Via extra_args["row_seeds"] = [100, 101]
            dummy_sampler.p.seeds = [999, 998]
            out_row_seeds = s_fn(
                cfg_denoiser,
                x_b2.clone(),
                sigmas=disc_sigmas.clone(),
                extra_args={**base_extra, "row_seeds": [100, 101], "seed": 100},
                disable=True,
            )
            diff0 = float((out_row_seeds[0:1] - out_100).abs().max().item())
            diff1 = float((out_row_seeds[1:2] - out_101).abs().max().item())
            assert diff0 < 1e-6, f"{cid} row_seeds row 0 max_abs_diff={diff0}"
            assert diff1 < 1e-6, f"{cid} row_seeds row 1 max_abs_diff={diff1}"

            # 1b. Via model.sampler.p.seeds = [100, 101]
            dummy_sampler.p.seeds = [100, 101]
            out_p_seeds = s_fn(
                cfg_denoiser,
                x_b2.clone(),
                sigmas=disc_sigmas.clone(),
                extra_args=dict(base_extra),
                disable=True,
            )
            diff0_p = float((out_p_seeds[0:1] - out_100).abs().max().item())
            diff1_p = float((out_p_seeds[1:2] - out_101).abs().max().item())
            assert diff0_p < 1e-6, f"{cid} p.seeds row 0 max_abs_diff={diff0_p}"
            assert diff1_p < 1e-6, f"{cid} p.seeds row 1 max_abs_diff={diff1_p}"

            # 1c. Multi-group single-row split: batch_size=1 with extra_args["seed"]=101 while p.seeds=[100, 101]
            out_split_row1 = s_fn(
                cfg_denoiser,
                x_101.clone(),
                sigmas=disc_sigmas.clone(),
                extra_args={**base_extra, "seed": 101},
                disable=True,
            )
            diff_split = float((out_split_row1 - out_101).abs().max().item())
            assert diff_split < 1e-6, f"{cid} split row 1 max_abs_diff={diff_split}"

        # 2. Native pipeline (guider.model_options["row_seeds"] = [100, 101]) across RES 2M, RES 2S, DEIS 2M
        #    and gaussian / fractal / brownian / laplacian noise generators
        unet_flow = _make_native_toy_unet(flow=True)
        flow_sigmas = comfy.samplers.calculate_sigmas(unet_flow.get_model_object("model_sampling"), "bong_tangent", 4)

        for cid in ("res_2m", "res_2s", "deis_2m"):
            sampler_obj = comfy.samplers.sampler_object(cid)
            for noise_t in ("gaussian", "fractal", "brownian", "laplacian"):
                res4lyf_adapter.set_active_options(
                    {
                        "override_options": True,
                        "eta": 0.65,
                        "eta_substep": 0.65,
                        "noise_sampler_type": noise_t,
                        "noise_sampler_type_substep": noise_t,
                    }
                )
                try:
                    g100 = comfy.samplers.CFGGuider(unet_flow)
                    g100.set_conds([], [])
                    g100.set_cfg(1.0)
                    out_n100 = g100.sample(
                        x_100.clone(),
                        torch.zeros_like(x_100),
                        sampler_obj,
                        flow_sigmas.clone(),
                        disable_pbar=True,
                        seed=100,
                    )

                    g101 = comfy.samplers.CFGGuider(unet_flow)
                    g101.set_conds([], [])
                    g101.set_cfg(1.0)
                    out_n101 = g101.sample(
                        x_101.clone(),
                        torch.zeros_like(x_101),
                        sampler_obj,
                        flow_sigmas.clone(),
                        disable_pbar=True,
                        seed=101,
                    )

                    gb2 = comfy.samplers.CFGGuider(unet_flow)
                    gb2.set_conds([], [])
                    gb2.set_cfg(1.0)
                    gb2.model_options["row_seeds"] = [100, 101]
                    out_nb2 = gb2.sample(
                        x_b2.clone(),
                        torch.zeros_like(x_b2),
                        sampler_obj,
                        flow_sigmas.clone(),
                        disable_pbar=True,
                        seed=100,
                    )
                    d0 = float((out_nb2[0:1] - out_n100).abs().max().item())
                    d1 = float((out_nb2[1:2] - out_n101).abs().max().item())
                    assert d0 < 1e-6, f"Native {cid} ({noise_t}) row 0 max_abs_diff={d0}"
                    assert d1 < 1e-6, f"Native {cid} ({noise_t}) row 1 max_abs_diff={d1}"
                finally:
                    res4lyf_adapter.clear_active_options()

        # 3. PackedNoiseGenerator + 3D packed multi-stream latent sampling per-row bit-exactness
        shapes_b1 = [(1, 4, 2, 4, 4), (1, 4, 8)]
        shapes_b2 = [(2, 4, 2, 4, 4), (2, 4, 8)]
        flat_n = 4 * 2 * 4 * 4 + 4 * 8  # 160
        for packed_tail in ((1, flat_n), (10, 16)):
            xp_100 = torch.randn(1, *packed_tail, dtype=torch.float64, generator=torch.Generator().manual_seed(100))
            xp_101 = torch.randn(1, *packed_tail, dtype=torch.float64, generator=torch.Generator().manual_seed(101))
            xp_b2 = torch.cat([xp_100, xp_101], dim=0)

            for noise_t in ("gaussian", "fractal", "brownian", "laplacian"):
                cls = NOISE_GENERATOR_CLASSES[noise_t]
                g100 = PackedNoiseGenerator(cls, xp_100, shapes_b1, seed=100, sigma_min=0.01, sigma_max=1.0)
                g101 = PackedNoiseGenerator(cls, xp_101, shapes_b1, seed=101, sigma_min=0.01, sigma_max=1.0)
                gb2 = PackedNoiseGenerator(cls, xp_b2, shapes_b2, seed=[100, 101], sigma_min=0.01, sigma_max=1.0)
                assert isinstance(gb2, BatchedNoiseGenerator)
                if noise_t == "fractal":
                    g100.update(alpha=1.0, k=1.0, scale=0.1)
                    g101.update(alpha=1.0, k=1.0, scale=0.1)
                    gb2.update(alpha=1.0, k=1.0, scale=0.1)
                for s_hi, s_lo in ((0.9, 0.6), (0.6, 0.3)):
                    sig_hi = torch.tensor(s_hi, dtype=torch.float64)
                    sig_lo = torch.tensor(s_lo, dtype=torch.float64)
                    n100 = g100(sigma=sig_hi, sigma_next=sig_lo)
                    n101 = g101(sigma=sig_hi, sigma_next=sig_lo)
                    nb2 = gb2(sigma=sig_hi, sigma_next=sig_lo)
                    assert nb2.shape == xp_b2.shape
                    assert float((nb2[0:1] - n100).abs().max().item()) < 1e-6, f"Packed {noise_t} {packed_tail} row 0 mismatch"
                    assert float((nb2[1:2] - n101).abs().max().item()) < 1e-6, f"Packed {noise_t} {packed_tail} row 1 mismatch"

        # Full sample_rk_beta run on packed [B, 1, N] multi-stream latent
        def wrapped_native(x, sigma, **kwargs):
            return x * 0.15

        wrapped_native.inner_model = types.SimpleNamespace(inner_model=unet_flow.model, conds={})

        xp_100_f32 = torch.randn(1, 1, flat_n, generator=torch.Generator().manual_seed(100))
        xp_101_f32 = torch.randn(1, 1, flat_n, generator=torch.Generator().manual_seed(101))
        xp_b2_f32 = torch.cat([xp_100_f32, xp_101_f32], dim=0)
        for rk_t in ("res_2m", "res_2s"):
            p_out_100 = sample_rk_beta(
                wrapped_native,
                xp_100_f32.clone(),
                flow_sigmas.clone(),
                extra_args={"model_options": {"transformer_options": {}}},
                disable=True,
                rk_type=rk_t,
                eta=0.6,
                eta_substep=0.6,
                noise_sampler_type="fractal",
                noise_sampler_type_substep="laplacian",
                noise_seed=100,
                latent_shapes=shapes_b1,
            )
            p_out_101 = sample_rk_beta(
                wrapped_native,
                xp_101_f32.clone(),
                flow_sigmas.clone(),
                extra_args={"model_options": {"transformer_options": {}}},
                disable=True,
                rk_type=rk_t,
                eta=0.6,
                eta_substep=0.6,
                noise_sampler_type="fractal",
                noise_sampler_type_substep="laplacian",
                noise_seed=101,
                latent_shapes=shapes_b1,
            )
            p_out_b2 = sample_rk_beta(
                wrapped_native,
                xp_b2_f32.clone(),
                flow_sigmas.clone(),
                extra_args={"model_options": {"transformer_options": {}}},
                disable=True,
                rk_type=rk_t,
                eta=0.6,
                eta_substep=0.6,
                noise_sampler_type="fractal",
                noise_sampler_type_substep="laplacian",
                noise_seed=[100, 101],
                latent_shapes=shapes_b2,
            )
            assert float((p_out_b2[0:1] - p_out_100).abs().max().item()) < 1e-6
            assert float((p_out_b2[1:2] - p_out_101).abs().max().item()) < 1e-6

        # Explicit integer noise_seed in extra_options overrides per-row list cleanly
        eo_override_out = sample_rk_beta(
            wrapped_native,
            x_b2.clone(),
            flow_sigmas.clone(),
            extra_args={"model_options": {"transformer_options": {}}},
            disable=True,
            rk_type="res_2m",
            eta=0.5,
            eta_substep=0.5,
            noise_seed=[100, 101],
            extra_options="noise_seed=777",
        )
        eo_ref_out = sample_rk_beta(
            wrapped_native,
            x_b2.clone(),
            flow_sigmas.clone(),
            extra_args={"model_options": {"transformer_options": {}}},
            disable=True,
            rk_type="res_2m",
            eta=0.5,
            eta_substep=0.5,
            noise_seed=777,
        )
        assert float((eo_override_out - eo_ref_out).abs().max().item()) < 1e-6
    finally:
        res4lyf_adapter.clear_active_options()


def main() -> int:
    with tempfile.TemporaryDirectory() as data_dir:
        _bootstrap_cpu(data_dir)
        test_isolation_and_pywt_fallback()
        test_registration_curated_and_full()
        test_all_schedulers_flow_discrete_edm()
        test_native_and_classic_sampling_cpu()
        test_script_ui_and_lifecycle()
        test_batch_per_row_seed_invariance()
    print("test_res4lyf_extension: ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
