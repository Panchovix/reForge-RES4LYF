"""Adapter layer connecting RES4LYF's math core to reForge native and classic pipelines."""

from __future__ import annotations

import contextvars
import dataclasses
import logging
import math
import numbers
import os
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch

EXT_ROOT = os.path.dirname(os.path.abspath(__file__))
if EXT_ROOT not in sys.path:
    sys.path.insert(0, EXT_ROOT)

from res4lyf_core import sigmas as sigmas_core
from res4lyf_core.beta import (
    IMPLICIT_TYPE_NAMES,
    NOISE_GENERATOR_NAMES_SIMPLE,
    NOISE_MODE_NAMES,
    RK_SAMPLER_NAMES_BETA_FOLDERS,
    process_sampler_name,
    rk_sampler_beta,
)

logger = logging.getLogger("reForge-RES4LYF")

NOISE_TYPE_CHOICES: Tuple[str, ...] = tuple(
    dict.fromkeys(["gaussian", "brownian", "fractal", "perlin", "studentt", "laplacian", "uniform", "wavelet", *NOISE_GENERATOR_NAMES_SIMPLE])
)
NOISE_MODE_CHOICES: Tuple[str, ...] = tuple(NOISE_MODE_NAMES)
IMPLICIT_TYPE_CHOICES: Tuple[str, ...] = tuple(IMPLICIT_TYPE_NAMES)

_ACTIVE_OPTIONS: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar("res4lyf_active_options", default=None)

_OWNED_SAMPLER_NAMES: set[str] = set()
_OWNED_COMFY_SAMPLER_IDS: set[str] = set()
_OWNED_SCHEDULER_NAMES: set[str] = set()
_OWNED_SCHEDULER_LABELS: set[str] = set()


def set_active_options(options: Optional[Dict[str, Any]]) -> None:
    """Bind per-generation RES4LYF overrides for the active sampling context."""
    _ACTIVE_OPTIONS.set(dict(options) if options else None)


def get_active_options() -> Optional[Dict[str, Any]]:
    """Return active per-generation RES4LYF overrides, if any."""
    return _ACTIVE_OPTIONS.get()


def clear_active_options() -> None:
    """Reset per-generation RES4LYF overrides."""
    _ACTIVE_OPTIONS.set(None)


def _slugify_rk(rk_spec: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", rk_spec.lower()).strip("_")
    return f"res4lyf_{slug}"


_CURATED_SAMPLER_SPECS: List[Dict[str, Any]] = [
    {"label": "RES 2M", "comfy_id": "res_2m", "rk_spec": "multistep/res_2m", "eta": 0.5, "eta_substep": 0.5, "second_order": False},
    {"label": "RES 3M", "comfy_id": "res_3m", "rk_spec": "multistep/res_3m", "eta": 0.5, "eta_substep": 0.5, "second_order": False},
    {"label": "RES 2S", "comfy_id": "res_2s", "rk_spec": "exponential/res_2s", "eta": 0.5, "eta_substep": 0.5, "second_order": True},
    {"label": "RES 3S", "comfy_id": "res_3s", "rk_spec": "exponential/res_3s", "eta": 0.5, "eta_substep": 0.5, "second_order": True},
    {"label": "RES 5S", "comfy_id": "res_5s", "rk_spec": "exponential/res_5s", "eta": 0.5, "eta_substep": 0.5, "second_order": True},
    {"label": "RES 6S", "comfy_id": "res_6s", "rk_spec": "exponential/res_6s", "eta": 0.5, "eta_substep": 0.5, "second_order": True},
    {"label": "RES 2M ODE", "comfy_id": "res_2m_ode", "rk_spec": "multistep/res_2m", "eta": 0.0, "eta_substep": 0.0, "second_order": False},
    {"label": "RES 3M ODE", "comfy_id": "res_3m_ode", "rk_spec": "multistep/res_3m", "eta": 0.0, "eta_substep": 0.0, "second_order": False},
    {"label": "RES 2S ODE", "comfy_id": "res_2s_ode", "rk_spec": "exponential/res_2s", "eta": 0.0, "eta_substep": 0.0, "second_order": True},
    {"label": "RES 3S ODE", "comfy_id": "res_3s_ode", "rk_spec": "exponential/res_3s", "eta": 0.0, "eta_substep": 0.0, "second_order": True},
    {"label": "RES 5S ODE", "comfy_id": "res_5s_ode", "rk_spec": "exponential/res_5s", "eta": 0.0, "eta_substep": 0.0, "second_order": True},
    {"label": "RES 6S ODE", "comfy_id": "res_6s_ode", "rk_spec": "exponential/res_6s", "eta": 0.0, "eta_substep": 0.0, "second_order": True},
    {"label": "DEIS 2M", "comfy_id": "deis_2m", "rk_spec": "multistep/deis_2m", "eta": 0.5, "eta_substep": 0.5, "second_order": False},
    {"label": "DEIS 3M", "comfy_id": "deis_3m", "rk_spec": "multistep/deis_3m", "eta": 0.5, "eta_substep": 0.5, "second_order": False},
    {"label": "DEIS 2M ODE", "comfy_id": "deis_2m_ode", "rk_spec": "multistep/deis_2m", "eta": 0.0, "eta_substep": 0.0, "second_order": False},
    {"label": "DEIS 3M ODE", "comfy_id": "deis_3m_ode", "rk_spec": "multistep/deis_3m", "eta": 0.0, "eta_substep": 0.0, "second_order": False},
    {"label": "RES 2S Stable", "comfy_id": "res_2s_stable", "rk_spec": "exponential/res_2s_stable", "eta": 0.5, "eta_substep": 0.5, "second_order": True},
    {"label": "RES 4S Krogstad", "comfy_id": "res_4s_krogstad", "rk_spec": "exponential/res_4s_krogstad", "eta": 0.5, "eta_substep": 0.5, "second_order": True},
]


def _build_extended_sampler_specs() -> List[Dict[str, Any]]:
    curated_rks = {spec["rk_spec"] for spec in _CURATED_SAMPLER_SPECS}
    specs: List[Dict[str, Any]] = []
    seen_ids = {spec["comfy_id"] for spec in _CURATED_SAMPLER_SPECS}
    for rk_spec in RK_SAMPLER_NAMES_BETA_FOLDERS:
        if rk_spec == "none" or rk_spec in curated_rks:
            continue
        comfy_id = _slugify_rk(rk_spec)
        if comfy_id in seen_ids:
            continue
        seen_ids.add(comfy_id)
        is_multi = not rk_spec.startswith("multistep/") and rk_spec != "linear/euler"
        specs.append(
            {
                "label": f"RES4LYF: {rk_spec}",
                "comfy_id": comfy_id,
                "rk_spec": rk_spec,
                "eta": 0.5,
                "eta_substep": 0.5,
                "second_order": is_multi,
            }
        )
    return specs


_EXTENDED_SAMPLER_SPECS: List[Dict[str, Any]] = _build_extended_sampler_specs()


def get_sampler_counts() -> Tuple[int, int, int]:
    """Return (curated_count, extended_count, total_count)."""
    curated = len(_CURATED_SAMPLER_SPECS)
    remaining = len(_EXTENDED_SAMPLER_SPECS)
    return curated, remaining, curated + remaining


def _is_native_sampler_call(model: Any, extra_args: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(extra_args, dict) or "model_options" not in extra_args:
        return False
    inner = getattr(model, "inner_model", None)
    if inner is None or hasattr(inner, "get_eps") or hasattr(inner, "get_v"):
        return False
    base = getattr(inner, "inner_model", None)
    return base is not None and hasattr(base, "model_sampling")


class _ClassicBaseModelProxy:
    """Expose Comfy BaseModel attributes expected by RES4LYF on classic A1111 denoiser wrappers."""

    def __init__(self, orig_base: Any, unet: Any, device: torch.device):
        self._orig = orig_base
        self._unet = unet
        self.device = device

    @property
    def model_sampling(self):
        ms = None
        if self._unet is not None and hasattr(self._unet, "get_model_object"):
            ms = self._unet.get_model_object("model_sampling")
        if ms is None:
            ms = getattr(self._orig, "model_sampling", None)
        if ms is not None and not hasattr(ms, "calculate_denoised"):
            import comfy.model_sampling

            class _EPSFallback(comfy.model_sampling.EPS):
                def __init__(self, inner_ms):
                    self._inner_ms = inner_ms

                def __getattr__(self, name: str) -> Any:
                    return getattr(self._inner_ms, name)

            return _EPSFallback(ms)
        return ms

    @property
    def diffusion_model(self):
        if self._unet is not None and hasattr(self._unet, "model") and hasattr(self._unet.model, "diffusion_model"):
            return self._unet.model.diffusion_model
        inner_model = getattr(self._orig, "model", None)
        return getattr(inner_model, "diffusion_model", inner_model)

    @property
    def latent_format(self):
        if self._unet is not None and hasattr(self._unet, "model"):
            return getattr(self._unet.model, "latent_format", None)
        return getattr(self._orig, "latent_format", None)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


class _ClassicInnerModelProxy:
    """Expose CFGGuider-compatible inner_model metadata around CompVisDenoiser/CompVisVDenoiser."""

    def __init__(self, denoiser: Any, orig_inner: Any, unet: Any, device: torch.device, cond_scale: float, sigmas: torch.Tensor):
        self._denoiser = denoiser
        self.inner_model = _ClassicBaseModelProxy(orig_inner, unet, device)
        self.model_patcher = unet
        self.cfg = float(cond_scale)
        self.sigmas = getattr(denoiser, "sigmas", sigmas)
        self.conds: Dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._denoiser, name)


class _ClassicModelAdapter:
    """Wrap A1111 CFGDenoiserKDiffusion for sample_rk_beta while stripping Comfy-only kwargs."""

    def __init__(self, model_wrap_cfg: Any, extra_args: Dict[str, Any], device: torch.device, sigmas: torch.Tensor):
        self._cfg_denoiser = model_wrap_cfg
        self._base_extra_args = extra_args
        denoiser = model_wrap_cfg.inner_model
        orig_base = getattr(denoiser, "inner_model", None)
        unet = getattr(denoiser, "model_patcher", None)
        if unet is None and hasattr(orig_base, "forge_objects"):
            unet = getattr(orig_base.forge_objects, "unet", None)
        cond_scale = extra_args.get("cond_scale", 7.0)
        self.inner_model = _ClassicInnerModelProxy(denoiser, orig_base, unet, device, cond_scale if cond_scale is not None else 7.0, sigmas)

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        out_dtype = x.dtype
        out_device = x.device
        forward_kwargs = {
            "uncond": kwargs.get("uncond", self._base_extra_args.get("uncond")),
            "cond": kwargs.get("cond", self._base_extra_args.get("cond")),
            "cond_scale": kwargs.get("cond_scale", self._base_extra_args.get("cond_scale", 7.0)),
            "s_min_uncond": kwargs.get("s_min_uncond", self._base_extra_args.get("s_min_uncond", 0.0)),
            "image_cond": kwargs.get("image_cond", self._base_extra_args.get("image_cond")),
        }
        denoised = self._cfg_denoiser(x, sigma, **forward_kwargs)
        return denoised.to(device=out_device, dtype=out_dtype)


def _get_default_dtype_setting() -> str:
    try:
        from modules import shared

        return str(shared.opts.data.get("res4lyf_default_dtype", "float64"))
    except Exception:
        return "float64"


def _merge_extra_options(user_extra_options: str, default_dtype: str) -> str:
    lines = [line for line in (user_extra_options or "").splitlines() if line.strip()]
    has_default_dtype = any(re.match(r"^\s*default_dtype\s*=", line) for line in lines)
    if default_dtype == "float32" and not has_default_dtype:
        lines.append("default_dtype=float32")
    return "\n".join(lines)


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, numbers.Integral) and not isinstance(val, bool) and int(val) >= 0


def _resolve_seed(
    model: Any,
    extra_args: Dict[str, Any],
    active: Dict[str, Any],
    batch_size: int = 1,
) -> Union[int, List[int]]:
    override_seed = active.get("noise_seed", -1)
    if _is_nonneg_int(override_seed):
        return int(override_seed)
    if (
        isinstance(override_seed, (list, tuple))
        and len(override_seed) == batch_size
        and batch_size >= 1
        and all(_is_nonneg_int(s) for s in override_seed)
    ):
        return int(override_seed[0]) if batch_size == 1 else [int(s) for s in override_seed]

    model_options = extra_args.get("model_options")
    mo_row_seeds = model_options.get("row_seeds") if isinstance(model_options, dict) else None
    for row_seeds in (extra_args.get("row_seeds"), mo_row_seeds, extra_args.get("seeds")):
        if (
            isinstance(row_seeds, (list, tuple))
            and len(row_seeds) == batch_size
            and batch_size >= 1
            and all(_is_nonneg_int(s) for s in row_seeds)
        ):
            return int(row_seeds[0]) if batch_size == 1 else [int(s) for s in row_seeds]

    p = getattr(getattr(model, "sampler", None), "p", None)
    if p is None:
        p = getattr(model, "p", None)
    p_seeds = getattr(p, "seeds", None) if p is not None else None
    if (
        isinstance(p_seeds, (list, tuple))
        and batch_size > 1
        and len(p_seeds) >= batch_size
        and all(_is_nonneg_int(s) for s in p_seeds[:batch_size])
    ):
        return [int(s) for s in p_seeds[:batch_size]]

    seed = extra_args.get("seed")
    if (
        isinstance(seed, (list, tuple))
        and len(seed) == batch_size
        and batch_size >= 1
        and all(_is_nonneg_int(s) for s in seed)
    ):
        return int(seed[0]) if batch_size == 1 else [int(s) for s in seed]
    if _is_nonneg_int(seed):
        return int(seed)

    if isinstance(p_seeds, (list, tuple)) and p_seeds and _is_nonneg_int(p_seeds[0]):
        return int(p_seeds[0])
    return -1


def make_res4lyf_sampler_fn(spec: Dict[str, Any]) -> Callable[..., torch.Tensor]:
    """Build a Comfy/k-diffusion compatible sampling function for a RES4LYF RK method."""
    rk_spec = spec["rk_spec"]
    default_eta = float(spec.get("eta", 0.5))
    default_eta_substep = float(spec.get("eta_substep", default_eta))

    def _sample_res4lyf(
        model: Any,
        x: torch.Tensor,
        sigmas: torch.Tensor,
        extra_args: Optional[Dict[str, Any]] = None,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        disable: Optional[bool] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if sigmas is None or len(sigmas) <= 1:
            return x

        raw_extra = dict(extra_args or {})
        native_path = _is_native_sampler_call(model, raw_extra)
        if native_path:
            adapter_model = model
            call_extra = raw_extra
        else:
            adapter_model = _ClassicModelAdapter(model, raw_extra, x.device, sigmas)
            call_extra = dict(raw_extra)
            call_extra.setdefault("model_options", {})
            call_extra["model_options"].setdefault("transformer_options", {})

        active = get_active_options()
        use_override = bool(active and active.get("override_options"))
        rk_type, implicit_sampler_name = process_sampler_name(rk_spec)

        implicit_diag = 1 if rk_spec.startswith("diag_implicit/") else 0
        implicit_full = 1 if rk_spec.startswith("fully_implicit/") else 0

        batch_size = int(x.shape[0]) if x.ndim >= 1 else 1

        if use_override:
            eta = float(active.get("eta", default_eta))
            eta_substep = float(active.get("eta_substep", default_eta_substep))
            s_noise = float(active.get("s_noise", 1.0))
            d_noise = float(active.get("d_noise", 1.0))
            noise_type = str(active.get("noise_sampler_type", "gaussian"))
            noise_mode = str(active.get("noise_mode_sde", "hard"))
            substep_noise_type = str(active.get("noise_sampler_type_substep", "gaussian"))
            substep_noise_mode = str(active.get("noise_mode_sde_substep", "hard"))
            momentum = float(active.get("momentum", 0.0))
            user_implicit = int(active.get("implicit_steps", 0) or 0)
            if rk_spec.startswith("diag_implicit/"):
                implicit_diag = user_implicit if user_implicit > 0 else implicit_diag
            elif rk_spec.startswith("fully_implicit/"):
                implicit_full = user_implicit if user_implicit > 0 else implicit_full
            elif user_implicit > 0:
                implicit_diag = user_implicit
            implicit_type = str(active.get("implicit_type", "predictor-corrector"))
            bongmath = bool(active.get("bongmath", True))
            extra_options_str = _merge_extra_options(str(active.get("extra_options", "")), _get_default_dtype_setting())
            noise_seed = _resolve_seed(model, call_extra, active, batch_size=batch_size)
        else:
            eta = default_eta
            eta_substep = default_eta_substep
            s_noise = 1.0
            d_noise = 1.0
            noise_type = "gaussian"
            noise_mode = "hard"
            substep_noise_type = "gaussian"
            substep_noise_mode = "hard"
            momentum = 0.0
            implicit_type = "predictor-corrector"
            bongmath = True
            extra_options_str = _merge_extra_options("", _get_default_dtype_setting())
            noise_seed = _resolve_seed(model, call_extra, {}, batch_size=batch_size)

        def _wrapped_callback(payload: Dict[str, Any]) -> None:
            if callback is None:
                return
            if not native_path and payload.get("final", False):
                return
            payload.setdefault("sigma_hat", payload.get("sigma"))
            callback(payload)

        return rk_sampler_beta.sample_rk_beta(
            adapter_model,
            x,
            sigmas,
            sigmas_override=None,
            extra_args=call_extra,
            callback=_wrapped_callback if callback is not None else None,
            disable=disable,
            rk_type=rk_type,
            implicit_sampler_name=implicit_sampler_name,
            noise_sampler_type=noise_type,
            noise_sampler_type_substep=substep_noise_type,
            noise_mode_sde=noise_mode,
            noise_mode_sde_substep=substep_noise_mode,
            eta=eta,
            eta_substep=eta_substep,
            s_noise=s_noise,
            s_noise_substep=s_noise,
            d_noise=d_noise,
            momentum=momentum,
            implicit_type=implicit_type,
            implicit_type_substeps=implicit_type,
            implicit_steps_diag=implicit_diag,
            implicit_steps_full=implicit_full,
            noise_seed=noise_seed,
            BONGMATH=bongmath,
            extra_options=extra_options_str,
        )

    _sample_res4lyf.__name__ = f"sample_{spec['comfy_id']}"
    _sample_res4lyf.__qualname__ = _sample_res4lyf.__name__
    return _sample_res4lyf


def _is_flow_sampling(model_sampling: Any) -> bool:
    import comfy.model_sampling

    if isinstance(model_sampling, comfy.model_sampling.CONST):
        return True
    try:
        return float(model_sampling.sigma_max) <= 1.05
    except Exception:
        return False


def _enforce_monotonic_descending(sigmas: torch.Tensor) -> torch.Tensor:
    out = sigmas.detach().to(device="cpu", dtype=torch.float32).clone()
    out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    if out.numel() == 0:
        return out
    out[-1] = 0.0
    for idx in range(out.numel() - 2, -1, -1):
        if out[idx] < out[idx + 1]:
            out[idx] = out[idx + 1]
    return out


def _project_unit_schedule(model_sampling: Any, unit_sigmas: torch.Tensor, *, raw_on_flow: bool = True) -> torch.Tensor:
    u = unit_sigmas.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).clone()
    if u.numel() == 0:
        return torch.FloatTensor([0.0])
    u[-1] = 0.0

    sigma_min = float(getattr(model_sampling, "sigma_min", 0.0))
    sigma_max = float(getattr(model_sampling, "sigma_max", 1.0))

    if _is_flow_sampling(model_sampling):
        if raw_on_flow:
            scaled = u * sigma_max if not math.isclose(sigma_max, 1.0, rel_tol=1e-4) else u
            scaled[-1] = 0.0
            return _enforce_monotonic_descending(scaled)

    if len(u) <= 2:
        return _enforce_monotonic_descending(torch.tensor([sigma_max, 0.0], dtype=torch.float32))

    body = u[:-1]
    if hasattr(model_sampling, "timestep") and hasattr(model_sampling, "sigma"):
        try:
            t_max = model_sampling.timestep(torch.as_tensor(sigma_max, dtype=torch.float32)).to(dtype=torch.float32, device="cpu")
            t_min = model_sampling.timestep(torch.as_tensor(sigma_min, dtype=torch.float32)).to(dtype=torch.float32, device="cpu")
            t_vals = t_min + body * (t_max - t_min)
            mapped = model_sampling.sigma(t_vals).to(device="cpu", dtype=torch.float32)
            out = torch.cat([mapped, torch.zeros(1, dtype=torch.float32)])
            return _enforce_monotonic_descending(out)
        except Exception:
            pass

    mapped = sigma_min + body * (sigma_max - sigma_min)
    out = torch.cat([mapped, torch.zeros(1, dtype=torch.float32)])
    return _enforce_monotonic_descending(out)


def _safe_bong_tangent_unit(steps: int, *, start: float = 1.0, middle: float = 0.5, end: float = 0.0, pivot_1: float = 0.6, pivot_2: float = 0.6, slope_1: float = 0.2, slope_2: float = 0.2, pad: bool = False) -> torch.Tensor:
    if steps <= 0:
        return torch.FloatTensor([0.0])
    if steps == 1:
        return torch.FloatTensor([start, end])
    if pad and steps >= 3:
        raw = sigmas_core.bong_tangent_scheduler(
            None,
            steps - 1,
            start=start,
            middle=middle,
            end=end,
            pivot_1=pivot_1,
            pivot_2=pivot_2,
            slope_1=slope_1,
            slope_2=slope_2,
            pad=True,
        )
        return raw.float()
    return sigmas_core.bong_tangent_scheduler(
        None,
        steps,
        start=start,
        middle=middle,
        end=end,
        pivot_1=pivot_1,
        pivot_2=pivot_2,
        slope_1=slope_1,
        slope_2=slope_2,
        pad=False,
    ).float()


def _make_scheduler_specs() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    def _from_unit(unit_fn: Callable[[int], torch.Tensor], *, raw_on_flow: bool = True) -> Callable[[Any, int], torch.Tensor]:
        def _handler(model_sampling: Any, steps: int) -> torch.Tensor:
            if steps <= 0:
                return torch.FloatTensor([0.0])
            if steps == 1:
                return torch.FloatTensor([float(getattr(model_sampling, "sigma_max", 1.0)), 0.0])
            unit = unit_fn(steps)
            return _project_unit_schedule(model_sampling, unit, raw_on_flow=raw_on_flow)

        return _handler

    def _beta_handler(alpha: float, beta: float) -> Callable[[Any, int], torch.Tensor]:
        def _handler(model_sampling: Any, steps: int) -> torch.Tensor:
            import comfy.samplers

            if steps <= 0:
                return torch.FloatTensor([0.0])
            if steps == 1:
                return torch.FloatTensor([float(getattr(model_sampling, "sigma_max", 1.0)), 0.0])
            out = comfy.samplers.beta_scheduler(model_sampling, steps, alpha=alpha, beta=beta)
            return _enforce_monotonic_descending(out)

        return _handler

    def _simple_exponential_handler(model_sampling: Any, steps: int) -> torch.Tensor:
        if steps <= 0:
            return torch.FloatTensor([0.0])
        if steps == 1:
            return torch.FloatTensor([float(getattr(model_sampling, "sigma_max", 1.0)), 0.0])
        if hasattr(model_sampling, "sigmas") and len(getattr(model_sampling, "sigmas", ())) >= 2:
            proxy = type("_MSProxy", (), {"model_sampling": model_sampling})()
            out = sigmas_core.get_sigmas_simple_exponential(proxy, steps)
            return _enforce_monotonic_descending(out)
        unit = torch.linspace(1.0, 0.0, steps + 1) * torch.linspace(1.0, 0.0, steps + 1)
        return _project_unit_schedule(model_sampling, unit, raw_on_flow=True)

    def _linear_quadratic_handler(model_sampling: Any, steps: int) -> torch.Tensor:
        import comfy.samplers

        if steps <= 0:
            return torch.FloatTensor([0.0])
        if steps == 1:
            return torch.FloatTensor([float(getattr(model_sampling, "sigma_max", 1.0)), 0.0])
        out = comfy.samplers.linear_quadratic_schedule(model_sampling, steps, threshold_noise=0.025, linear_steps=max(steps // 2, 1))
        return _enforce_monotonic_descending(out)

    curated = [
        {
            "name": "bong_tangent",
            "label": "Bong Tangent",
            "handler": _from_unit(lambda steps: _safe_bong_tangent_unit(steps)),
        },
        {
            "name": "beta57",
            "label": "Beta 57",
            "handler": _beta_handler(0.5, 0.7),
        },
        {
            "name": "simple_exponential",
            "label": "Simple Exponential",
            "handler": _simple_exponential_handler,
        },
        {
            "name": "tan",
            "label": "Tan",
            "handler": _from_unit(
                lambda steps: sigmas_core.tan_scheduler().main(
                    steps=steps + 1,
                    offset=max(steps * 0.5, 0.5),
                    slope=0.25,
                    start=1.0,
                    end=0.0,
                    sgm=False,
                    pad=False,
                )[0]
            ),
        },
        {
            "name": "tan_2stage",
            "label": "Tan 2-Stage",
            "handler": _from_unit(
                lambda steps: _safe_bong_tangent_unit(steps, start=1.0, middle=0.5, end=0.0, pivot_1=0.35, pivot_2=0.7, slope_1=0.3, slope_2=0.3)
            ),
        },
    ]

    extended = [
        {
            "name": "res4lyf_bong_tangent_pad",
            "label": "RES4LYF: Bong Tangent (Pad)",
            "handler": _from_unit(lambda steps: _safe_bong_tangent_unit(steps, pad=True)),
        },
        {
            "name": "res4lyf_bong_tangent_steep",
            "label": "RES4LYF: Bong Tangent (Steep)",
            "handler": _from_unit(lambda steps: _safe_bong_tangent_unit(steps, slope_1=0.6, slope_2=0.6)),
        },
        {
            "name": "res4lyf_bong_tangent_gentle",
            "label": "RES4LYF: Bong Tangent (Gentle)",
            "handler": _from_unit(lambda steps: _safe_bong_tangent_unit(steps, slope_1=0.1, slope_2=0.1)),
        },
        {
            "name": "res4lyf_beta_22",
            "label": "RES4LYF: Beta (0.2, 0.2)",
            "handler": _beta_handler(0.2, 0.2),
        },
        {
            "name": "res4lyf_beta_06_06",
            "label": "RES4LYF: Beta (0.6, 0.6)",
            "handler": _beta_handler(0.6, 0.6),
        },
        {
            "name": "res4lyf_beta_11",
            "label": "RES4LYF: Beta (1.0, 1.0)",
            "handler": _beta_handler(1.0, 1.0),
        },
        {
            "name": "res4lyf_linear_quadratic",
            "label": "RES4LYF: Linear Quadratic",
            "handler": _linear_quadratic_handler,
        },
        {
            "name": "res4lyf_constant",
            "label": "RES4LYF: Constant",
            "handler": _from_unit(
                lambda steps: torch.cat([torch.ones(steps, dtype=torch.float32), torch.zeros(1, dtype=torch.float32)])
                if steps < 3
                else torch.cat([sigmas_core.constant_scheduler().main(steps=steps, value_start=1.0, value_end=0.0, cutoff_percent=0.8)[0][:-1], torch.zeros(1, dtype=torch.float32)])
            ),
        },
        {
            "name": "res4lyf_sigmoid_logistic",
            "label": "RES4LYF: Sigmoid Logistic",
            "handler": _from_unit(lambda steps: sigmas_core.sigmas_sigmoid().main(torch.linspace(1.0, 0.0, steps + 1), "logistic", 4.0, -0.5, True)[0]),
        },
        {
            "name": "res4lyf_sigmoid_tanh",
            "label": "RES4LYF: Sigmoid Tanh",
            "handler": _from_unit(lambda steps: sigmas_core.sigmas_sigmoid().main(torch.linspace(1.0, 0.0, steps + 1), "tanh", 3.0, -0.5, True)[0]),
        },
        {
            "name": "res4lyf_easing_sine",
            "label": "RES4LYF: Easing Sine",
            "handler": _from_unit(lambda steps: sigmas_core.sigmas_easing().main(torch.linspace(1.0, 0.0, steps + 1), "sine", "in_out", True, True, 1.0)[0]),
        },
        {
            "name": "res4lyf_easing_cubic",
            "label": "RES4LYF: Easing Cubic",
            "handler": _from_unit(lambda steps: sigmas_core.sigmas_easing().main(torch.linspace(1.0, 0.0, steps + 1), "cubic", "in_out", True, True, 1.0)[0]),
        },
        {
            "name": "res4lyf_easing_expo",
            "label": "RES4LYF: Easing Expo",
            "handler": _from_unit(lambda steps: sigmas_core.sigmas_easing().main(torch.linspace(1.0, 0.0, steps + 1), "expo", "in_out", True, True, 1.0)[0]),
        },
        {
            "name": "res4lyf_smoothstep",
            "label": "RES4LYF: Smoothstep",
            "handler": _from_unit(lambda steps: sigmas_core.sigmas_smoothstep().main(torch.linspace(1.0, 0.0, steps + 1), 0.0, 1.0, "smoothstep")[0]),
        },
        {
            "name": "res4lyf_gaussian_cdf",
            "label": "RES4LYF: Gaussian CDF",
            "handler": _from_unit(lambda steps: sigmas_core.sigmas_gaussian_cdf().main(torch.linspace(1.0, 0.0, steps + 1), 0.5, 0.25, True)[0]),
        },
        {
            "name": "res4lyf_arcsine",
            "label": "RES4LYF: Arcsine",
            "handler": _from_unit(lambda steps: sigmas_core.sigmas_arcsine().main(torch.linspace(1.0, -1.0, steps + 1), True, True, 0.0, 1.0)[0]),
        },
        {
            "name": "res4lyf_harmonic_decay",
            "label": "RES4LYF: Harmonic Decay",
            "handler": _from_unit(lambda steps: sigmas_core.sigmas_harmonic_decay().main(steps, 1.0, 0.0, 0.2, 1.0, True)[0]),
        },
    ]

    return curated, extended


_CURATED_SCHEDULER_SPECS, _EXTENDED_SCHEDULER_SPECS = _make_scheduler_specs()


def get_scheduler_counts() -> Tuple[int, int, int]:
    """Return (curated_count, extended_count, total_count)."""
    curated = len(_CURATED_SCHEDULER_SPECS)
    remaining = len(_EXTENDED_SCHEDULER_SPECS)
    return curated, remaining, curated + remaining


def _make_classic_scheduler_wrapper(handler: Callable[[Any, int], torch.Tensor]) -> Callable[..., torch.Tensor]:
    def _classic_scheduler(n: int, sigma_min: float = 0.0, sigma_max: float = 1.0, inner_model: Any = None, device: Any = "cpu") -> torch.Tensor:
        model_sampling = None
        if inner_model is not None:
            patcher = getattr(inner_model, "model_patcher", None)
            if patcher is not None and hasattr(patcher, "get_model_object"):
                model_sampling = patcher.get_model_object("model_sampling")
            if model_sampling is None:
                model_sampling = getattr(getattr(inner_model, "inner_model", None), "model_sampling", None)
            if model_sampling is None:
                model_sampling = getattr(inner_model, "model_sampling", None)
        if model_sampling is None:
            model_sampling = dataclasses.make_dataclass("_MS", [("sigma_min", float), ("sigma_max", float)])(
                sigma_min=float(sigma_min), sigma_max=float(sigma_max)
            )
        return handler(model_sampling, n).to(device=device)

    return _classic_scheduler


def sync_registrations(*, show_all_samplers: bool = False, show_all_schedulers: bool = False) -> Tuple[int, int]:
    """Synchronize RES4LYF samplers and schedulers into reForge and ComfyUI registries."""
    import comfy.k_diffusion.sampling as k_sampling
    import comfy.samplers as comfy_samplers
    from modules import sd_samplers, sd_samplers_common, sd_samplers_kdiffusion, sd_schedulers
    from modules_forge import schedulers_extra

    desired_samplers = list(_CURATED_SAMPLER_SPECS) + (list(_EXTENDED_SAMPLER_SPECS) if show_all_samplers else [])
    desired_labels = {spec["label"] for spec in desired_samplers}
    desired_ids = {spec["comfy_id"] for spec in desired_samplers}

    # Remove previously registered RES4LYF entries that are no longer active
    stale_ids = _OWNED_COMFY_SAMPLER_IDS - desired_ids
    if stale_ids:
        comfy_samplers.SAMPLER_NAMES[:] = [s for s in comfy_samplers.SAMPLER_NAMES if s not in stale_ids]
        if hasattr(comfy_samplers.KSampler, "SAMPLERS"):
            comfy_samplers.KSampler.SAMPLERS[:] = [s for s in comfy_samplers.KSampler.SAMPLERS if s not in stale_ids]
        for sid in stale_ids:
            func_name = f"sample_{sid}"
            if hasattr(k_sampling, func_name):
                delattr(k_sampling, func_name)

    stale_labels = _OWNED_SAMPLER_NAMES - desired_labels
    if stale_labels:
        sd_samplers.all_samplers[:] = [s for s in sd_samplers.all_samplers if s.name not in stale_labels]
        for label in stale_labels:
            sd_samplers.all_samplers_map.pop(label, None)

    for spec in desired_samplers:
        comfy_id = spec["comfy_id"]
        label = spec["label"]
        func_name = f"sample_{comfy_id}"
        sampler_fn = getattr(k_sampling, func_name, None) if comfy_id in _OWNED_COMFY_SAMPLER_IDS else None
        if sampler_fn is None:
            sampler_fn = make_res4lyf_sampler_fn(spec)
            setattr(k_sampling, func_name, sampler_fn)
            _OWNED_COMFY_SAMPLER_IDS.add(comfy_id)

        if comfy_id not in comfy_samplers.SAMPLER_NAMES:
            comfy_samplers.SAMPLER_NAMES.append(comfy_id)
        if hasattr(comfy_samplers.KSampler, "SAMPLERS") and comfy_id not in comfy_samplers.KSampler.SAMPLERS:
            comfy_samplers.KSampler.SAMPLERS.append(comfy_id)

        if label not in sd_samplers.all_samplers_map:
            opts_dict = {"second_order": True} if spec.get("second_order") else {}
            sdata = sd_samplers_common.SamplerData(
                label,
                lambda model, fn=sampler_fn: sd_samplers_kdiffusion.KDiffusionSampler(fn, model),
                [comfy_id],
                opts_dict,
            )
            sd_samplers.all_samplers.append(sdata)
            sd_samplers.all_samplers_map[label] = sdata
            _OWNED_SAMPLER_NAMES.add(label)

    _OWNED_COMFY_SAMPLER_IDS.intersection_update(desired_ids)
    _OWNED_SAMPLER_NAMES.intersection_update(desired_labels)
    sd_samplers.set_samplers()

    desired_schedulers = list(_CURATED_SCHEDULER_SPECS) + (list(_EXTENDED_SCHEDULER_SPECS) if show_all_schedulers else [])
    desired_sched_names = {spec["name"] for spec in desired_schedulers}
    desired_sched_labels = {spec["label"] for spec in desired_schedulers}

    stale_sched_names = _OWNED_SCHEDULER_NAMES - desired_sched_names
    for sname in stale_sched_names:
        comfy_samplers.SCHEDULER_HANDLERS.pop(sname, None)
        if hasattr(comfy_samplers, "SCHEDULER_NAMES") and sname in comfy_samplers.SCHEDULER_NAMES:
            comfy_samplers.SCHEDULER_NAMES.remove(sname)
        schedulers_extra.SCHEDULER_HANDLERS.pop(sname, None)
        sd_schedulers.schedulers_map.pop(sname, None)
        sd_samplers_kdiffusion.k_diffusion_scheduler.pop(sname, None)

    stale_sched_labels = _OWNED_SCHEDULER_LABELS - desired_sched_labels
    if stale_sched_labels:
        sd_schedulers.schedulers[:] = [s for s in sd_schedulers.schedulers if s.label not in stale_sched_labels]
        for slabel in stale_sched_labels:
            sd_schedulers.schedulers_map.pop(slabel, None)

    for spec in desired_schedulers:
        sname = spec["name"]
        slabel = spec["label"]
        handler = spec["handler"]

        if sname not in comfy_samplers.SCHEDULER_HANDLERS:
            comfy_samplers.SCHEDULER_HANDLERS[sname] = comfy_samplers.SchedulerHandler(handler=handler, use_ms=True)
        if hasattr(comfy_samplers, "SCHEDULER_NAMES") and sname not in comfy_samplers.SCHEDULER_NAMES:
            comfy_samplers.SCHEDULER_NAMES.append(sname)
        if sname not in schedulers_extra.SCHEDULER_HANDLERS:
            schedulers_extra.SCHEDULER_HANDLERS[sname] = schedulers_extra.SchedulerHandler(handler=handler, use_ms=True)

        if slabel not in sd_schedulers.schedulers_map:
            classic_fn = _make_classic_scheduler_wrapper(handler)
            sched_obj = sd_schedulers.Scheduler(sname, slabel, classic_fn, need_inner_model=True)
            sd_schedulers.schedulers.append(sched_obj)
            sd_schedulers.schedulers_map[sname] = sched_obj
            sd_schedulers.schedulers_map[slabel] = sched_obj
            sd_samplers_kdiffusion.k_diffusion_scheduler[sname] = classic_fn

        _OWNED_SCHEDULER_NAMES.add(sname)
        _OWNED_SCHEDULER_LABELS.add(slabel)

    _OWNED_SCHEDULER_NAMES.intersection_update(desired_sched_names)
    _OWNED_SCHEDULER_LABELS.intersection_update(desired_sched_labels)
    return len(desired_samplers), len(desired_schedulers)
