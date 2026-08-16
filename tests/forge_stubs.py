"""Minimal fakes for the host modules `scripts/neo_krea2_conditioning.py` imports.

Installing these into `sys.modules` lets the extension be imported and its hook functions
called directly, with no Forge Neo checkout, no gradio and no GPU — the offline
stub-harness methodology from `knowledge.md`.  Iterating here takes seconds instead of a
round trip through a real generation.

Nothing here is expected to behave like the real thing beyond being importable and
recording what the extension asked for.  The one exception is `logger`, which keeps every
message: several of the extension's guarantees are "says so exactly once", and that is
only checkable if the lines are captured.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTENSION_SCRIPT = REPO_ROOT / "scripts" / "neo_krea2_conditioning.py"

#   every line the extension logged, newest last; cleared by `reset_log()`
LOG: list[tuple[str, str]] = []


class _Component:
    """Stands in for a gradio component; remembers its kwargs so a UI test can read them."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.value = kwargs.get("value", args[0] if args else None)
        self.do_not_save_to_config = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _make_gradio() -> types.ModuleType:
    gradio = types.ModuleType("gradio")
    for name in ("Slider", "Checkbox", "Markdown", "Row", "Accordion", "Number", "Textbox", "Dropdown"):
        setattr(gradio, name, type(name, (_Component,), {}))
    return gradio


def _make_modules() -> list[types.ModuleType]:
    modules = types.ModuleType("modules")
    modules.__path__ = []

    scripts = types.ModuleType("modules.scripts")
    scripts.AlwaysVisible = object()

    class Script:
        setup_for_ui_only = False
        is_img2img = False
        infotext_fields: list = []

        def title(self):
            return ""

        def show(self, is_img2img):
            return False

        def elem_id(self, item_id):
            return item_id

    scripts.Script = Script

    ui_components = types.ModuleType("modules.ui_components")
    ui_components.InputAccordion = type("InputAccordion", (_Component,), {})

    def _record(level):
        def log(message, *args, **kwargs):
            LOG.append((level, str(message)))

        return log

    processing = types.ModuleType("modules.processing")
    processing.logger = types.SimpleNamespace(
        debug=_record("debug"),
        info=_record("info"),
        warning=_record("warning"),
        error=_record("error"),
        exception=_record("error"),
    )

    modules.scripts = scripts
    modules.ui_components = ui_components
    modules.processing = processing
    return [modules, scripts, ui_components, processing]


def reset_log() -> None:
    LOG.clear()


def logged(fragment: str) -> list[str]:
    """Every captured message containing `fragment`."""
    return [message for _, message in LOG if fragment in message]


def install() -> None:
    """Put the fakes on `sys.modules`, idempotently."""
    if "gradio" not in sys.modules:
        sys.modules["gradio"] = _make_gradio()
    if "modules" not in sys.modules:
        for module in _make_modules():
            sys.modules[module.__name__] = module


def load_extension() -> types.ModuleType:
    """Import `scripts/neo_krea2_conditioning.py` by path, with the stubs in place."""
    install()

    if not EXTENSION_SCRIPT.is_file():
        raise FileNotFoundError(f"extension script not found: {EXTENSION_SCRIPT}")

    spec = importlib.util.spec_from_file_location("neo_krea2_conditioning_under_test", EXTENSION_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
