"""reForge extension wiring RES4LYF samplers, schedulers, and sampler options UI."""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Dict

import gradio as gr

EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXT_ROOT not in sys.path:
    sys.path.insert(0, EXT_ROOT)

from modules import script_callbacks, scripts, shared  # noqa: E402
from modules.infotext_utils import PasteField  # noqa: E402

import res4lyf_adapter  # noqa: E402

logger = logging.getLogger("reForge-RES4LYF")


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def _parse_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_int(value: Any, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _current_toggles() -> tuple[bool, bool]:
    data = getattr(getattr(shared, "opts", None), "data", None) or {}
    return bool(data.get("res4lyf_show_all_samplers", False)), bool(data.get("res4lyf_show_all_schedulers", False))


def _sync_from_opts() -> tuple[int, int]:
    show_all_samplers, show_all_schedulers = _current_toggles()
    return res4lyf_adapter.sync_registrations(
        show_all_samplers=show_all_samplers,
        show_all_schedulers=show_all_schedulers,
    )


def _hint_banner_html() -> str:
    show_all_samplers, show_all_schedulers = _current_toggles()
    cur_s, rem_s, tot_s = res4lyf_adapter.get_sampler_counts()
    cur_sch, rem_sch, tot_sch = res4lyf_adapter.get_scheduler_counts()

    if not show_all_samplers and not show_all_schedulers:
        msg = (
            f"Showing {cur_s} curated RES4LYF samplers and {cur_sch} schedulers by default. "
            f"You can enable the remaining {rem_s} samplers and {rem_sch} schedulers in "
            f"<b>Settings &rarr; RES4LYF</b> (requires Reload UI)."
        )
    elif show_all_samplers and show_all_schedulers:
        msg = (
            f"All {tot_s} RES4LYF samplers and {tot_sch} schedulers are active "
            f"(configurable in <b>Settings &rarr; RES4LYF</b>)."
        )
    elif show_all_samplers:
        msg = (
            f"All {tot_s} RES4LYF samplers are active; showing {cur_sch} curated schedulers "
            f"(enable the remaining {rem_sch} schedulers in <b>Settings &rarr; RES4LYF</b>)."
        )
    else:
        msg = (
            f"All {tot_sch} RES4LYF schedulers are active; showing {cur_s} curated samplers "
            f"(enable the remaining {rem_s} samplers in <b>Settings &rarr; RES4LYF</b>)."
        )
    return f"<p style='font-size:0.9em; opacity:0.88; margin:0 0 8px 0;'>{msg}</p>"


# Register early at script load time so ui.create_ui() dropdowns include RES4LYF samplers and schedulers
try:
    _sync_from_opts()
except Exception:
    logger.exception("Failed initial RES4LYF registration")


def _on_ui_settings() -> None:
    section = ("res4lyf", "RES4LYF")
    shared.opts.add_option(
        "res4lyf_show_all_samplers",
        shared.OptionInfo(
            False,
            "Show all remaining RES4LYF samplers (adds 100+ RK/exponential/implicit solvers to Sampler list)",
            section=section,
        ).needs_reload_ui(),
    )
    shared.opts.add_option(
        "res4lyf_show_all_schedulers",
        shared.OptionInfo(
            False,
            "Show all remaining RES4LYF schedulers (adds sigmoid/easing/constant/variant schedules to Schedule type list)",
            section=section,
        ).needs_reload_ui(),
    )
    shared.opts.add_option(
        "res4lyf_default_dtype",
        shared.OptionInfo(
            "float64",
            "RES4LYF internal RK/RNG precision",
            gr.Radio,
            {"choices": ["float64", "float32"]},
            section=section,
        ),
    )


def _on_before_ui() -> None:
    try:
        _sync_from_opts()
    except Exception:
        logger.exception("Failed to refresh RES4LYF registrations before UI")


script_callbacks.on_ui_settings(_on_ui_settings)
script_callbacks.on_before_ui(_on_before_ui)


class RES4LYFScript(scripts.Script):
    """Per-generation parameter overrides for RES4LYF samplers across classic and native families."""

    media_tabs = ("video", "audio")

    def title(self) -> str:
        return "RES4LYF"

    def show(self, is_img2img: bool) -> object:
        return scripts.AlwaysVisible

    def ui(self, is_img2img: bool):
        with gr.Accordion("RES4LYF", open=False):
            gr.HTML(_hint_banner_html())
            override_options = gr.Checkbox(
                value=False,
                label="Override RES4LYF sampler options",
                elem_id=self.elem_id("override"),
                info="When unchecked, each RES4LYF sampler runs with its built-in defaults (ODE=0.0, SDE=0.5).",
            )
            with gr.Row():
                eta = gr.Slider(minimum=0.0, maximum=2.0, step=0.05, value=0.5, label="ETA", elem_id=self.elem_id("eta"))
                eta_substep = gr.Slider(minimum=0.0, maximum=2.0, step=0.05, value=0.5, label="ETA Substep", elem_id=self.elem_id("eta_substep"))
                s_noise = gr.Slider(minimum=0.0, maximum=2.0, step=0.05, value=1.0, label="S Noise", elem_id=self.elem_id("s_noise"))
                d_noise = gr.Slider(minimum=0.5, maximum=1.5, step=0.01, value=1.0, label="D Noise", elem_id=self.elem_id("d_noise"))
            with gr.Row():
                noise_sampler_type = gr.Dropdown(
                    choices=list(res4lyf_adapter.NOISE_TYPE_CHOICES),
                    value="gaussian",
                    label="SDE Noise Type",
                    elem_id=self.elem_id("noise_type"),
                )
                noise_mode_sde = gr.Dropdown(
                    choices=list(res4lyf_adapter.NOISE_MODE_CHOICES),
                    value="hard",
                    label="SDE Noise Mode",
                    elem_id=self.elem_id("noise_mode"),
                )
                noise_sampler_type_substep = gr.Dropdown(
                    choices=list(res4lyf_adapter.NOISE_TYPE_CHOICES),
                    value="gaussian",
                    label="Substep Noise Type",
                    elem_id=self.elem_id("substep_noise_type"),
                )
                noise_mode_sde_substep = gr.Dropdown(
                    choices=list(res4lyf_adapter.NOISE_MODE_CHOICES),
                    value="hard",
                    label="Substep Noise Mode",
                    elem_id=self.elem_id("substep_noise_mode"),
                )
            with gr.Row():
                momentum = gr.Slider(minimum=-1.0, maximum=1.0, step=0.05, value=0.0, label="Momentum", elem_id=self.elem_id("momentum"))
                implicit_steps = gr.Slider(minimum=0, maximum=16, step=1, value=0, label="Implicit Steps", elem_id=self.elem_id("implicit_steps"))
                implicit_type = gr.Dropdown(
                    choices=list(res4lyf_adapter.IMPLICIT_TYPE_CHOICES),
                    value="predictor-corrector",
                    label="Implicit Type",
                    elem_id=self.elem_id("implicit_type"),
                )
                bongmath = gr.Checkbox(value=True, label="Bongmath", elem_id=self.elem_id("bongmath"))
            extra_options = gr.Textbox(
                value="",
                lines=2,
                label="Extra Options",
                placeholder="One key=value or flag per line (for example: default_dtype=float32)",
                elem_id=self.elem_id("extra_options"),
            )

        controls = [
            override_options,
            eta,
            eta_substep,
            s_noise,
            d_noise,
            noise_sampler_type,
            noise_mode_sde,
            noise_sampler_type_substep,
            noise_mode_sde_substep,
            momentum,
            implicit_steps,
            implicit_type,
            bongmath,
            extra_options,
        ]
        for comp in controls:
            comp.do_not_save_to_config = True

        self.infotext_fields = [
            PasteField(override_options, lambda d: _parse_bool(d.get("RES4LYF Override", False))),
            PasteField(eta, lambda d: _parse_float(d.get("RES4LYF ETA", 0.5), 0.5)),
            PasteField(eta_substep, lambda d: _parse_float(d.get("RES4LYF ETA Substep", 0.5), 0.5)),
            PasteField(s_noise, lambda d: _parse_float(d.get("RES4LYF S Noise", 1.0), 1.0)),
            PasteField(d_noise, lambda d: _parse_float(d.get("RES4LYF D Noise", 1.0), 1.0)),
            PasteField(noise_sampler_type, lambda d: d.get("RES4LYF Noise Type", "gaussian")),
            PasteField(noise_mode_sde, lambda d: d.get("RES4LYF Noise Mode", "hard")),
            PasteField(noise_sampler_type_substep, lambda d: d.get("RES4LYF Substep Noise Type", "gaussian")),
            PasteField(noise_mode_sde_substep, lambda d: d.get("RES4LYF Substep Noise Mode", "hard")),
            PasteField(momentum, lambda d: _parse_float(d.get("RES4LYF Momentum", 0.0), 0.0)),
            PasteField(implicit_steps, lambda d: _parse_int(d.get("RES4LYF Implicit Steps", 0), 0)),
            PasteField(implicit_type, lambda d: d.get("RES4LYF Implicit Type", "predictor-corrector")),
            PasteField(bongmath, lambda d: _parse_bool(d.get("RES4LYF Bongmath", True))),
            PasteField(extra_options, lambda d: d.get("RES4LYF Extra Options", "")),
        ]
        self.paste_field_names = [
            "res4lyf_override",
            "res4lyf_eta",
            "res4lyf_eta_substep",
            "res4lyf_s_noise",
            "res4lyf_d_noise",
            "res4lyf_noise_type",
            "res4lyf_noise_mode",
            "res4lyf_substep_noise_type",
            "res4lyf_substep_noise_mode",
            "res4lyf_momentum",
            "res4lyf_implicit_steps",
            "res4lyf_implicit_type",
            "res4lyf_bongmath",
            "res4lyf_extra_options",
        ]
        return controls

    def _collect_options(self, p: Any, *script_args: Any) -> Dict[str, Any]:
        defaults = [False, 0.5, 0.5, 1.0, 1.0, "gaussian", "hard", "gaussian", "hard", 0.0, 0, "predictor-corrector", True, ""]
        vals = list(script_args[:14]) + defaults[len(script_args) :]
        return {
            "override_options": _parse_bool(getattr(p, "res4lyf_override", vals[0])),
            "eta": _parse_float(getattr(p, "res4lyf_eta", vals[1]), 0.5),
            "eta_substep": _parse_float(getattr(p, "res4lyf_eta_substep", vals[2]), 0.5),
            "s_noise": _parse_float(getattr(p, "res4lyf_s_noise", vals[3]), 1.0),
            "d_noise": _parse_float(getattr(p, "res4lyf_d_noise", vals[4]), 1.0),
            "noise_sampler_type": str(getattr(p, "res4lyf_noise_type", vals[5]) or "gaussian"),
            "noise_mode_sde": str(getattr(p, "res4lyf_noise_mode", vals[6]) or "hard"),
            "noise_sampler_type_substep": str(getattr(p, "res4lyf_substep_noise_type", vals[7]) or "gaussian"),
            "noise_mode_sde_substep": str(getattr(p, "res4lyf_substep_noise_mode", vals[8]) or "hard"),
            "momentum": _parse_float(getattr(p, "res4lyf_momentum", vals[9]), 0.0),
            "implicit_steps": _parse_int(getattr(p, "res4lyf_implicit_steps", vals[10]), 0),
            "implicit_type": str(getattr(p, "res4lyf_implicit_type", vals[11]) or "predictor-corrector"),
            "bongmath": _parse_bool(getattr(p, "res4lyf_bongmath", vals[12])),
            "extra_options": str(getattr(p, "res4lyf_extra_options", vals[13]) or ""),
        }

    def before_process(self, p: Any, *script_args: Any) -> None:
        res4lyf_adapter.clear_active_options()

    def process_before_every_sampling(self, p: Any, *script_args: Any, **kwargs: Any) -> None:
        opts = self._collect_options(p, *script_args)
        if not opts["override_options"]:
            res4lyf_adapter.clear_active_options()
            return

        res4lyf_adapter.set_active_options(opts)
        extra = {
            "RES4LYF Override": True,
            "RES4LYF ETA": opts["eta"],
            "RES4LYF ETA Substep": opts["eta_substep"],
            "RES4LYF S Noise": opts["s_noise"],
            "RES4LYF D Noise": opts["d_noise"],
            "RES4LYF Noise Type": opts["noise_sampler_type"],
            "RES4LYF Noise Mode": opts["noise_mode_sde"],
            "RES4LYF Substep Noise Type": opts["noise_sampler_type_substep"],
            "RES4LYF Substep Noise Mode": opts["noise_mode_sde_substep"],
            "RES4LYF Momentum": opts["momentum"],
            "RES4LYF Implicit Steps": opts["implicit_steps"],
            "RES4LYF Implicit Type": opts["implicit_type"],
            "RES4LYF Bongmath": opts["bongmath"],
        }
        if opts["extra_options"].strip():
            extra["RES4LYF Extra Options"] = opts["extra_options"]
        p.extra_generation_params.update(extra)

    def postprocess(self, p: Any, processed: Any, *script_args: Any) -> None:
        res4lyf_adapter.clear_active_options()
