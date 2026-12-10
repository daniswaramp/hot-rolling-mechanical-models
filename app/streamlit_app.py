"""Plate Mill & Steckel Mill Prediction Platform: entry script (``streamlit run app/streamlit_app.py``).

This file only configures the page, draws the sidebar and routes each tab to its module:
``views/`` holds one module per tab, ``core/`` the calculation layer (models, scoring,
specification checks, optimizer, physics, remote compute). Nothing in ``core`` imports from
here, so every calculation can be driven from a test or a Modal container without a page.
"""

import importlib
import os
import sys

# Cap the BLAS/OpenMP worker pools BEFORE numpy is imported: each OpenBLAS
# worker thread commits ~28 MB of buffer memory on a many-core host, which by
# itself blew past the Streamlit Community Cloud free-tier budget (measured:
# numpy+pandas 271 MB uncapped vs 79 MB at 2 threads on 8 cores). This app's
# linear algebra is trivial (tree-model prediction, isotonic PAV), so 2 worker
# threads cost nothing in latency and leave the in-app refit some parallelism.
# setdefault keeps an operator-chosen setting in the deployment env authoritative.
for _thread_cap in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_cap, "2")

import streamlit as st  # noqa: E402

# The packages below live next to this file. `streamlit run` already puts the script folder on
# sys.path; the explicit insert keeps AppTest.from_file and any other launcher working too.
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

# NOTE: scipy is intentionally NOT imported at module level — its committed
# private memory is substantial and only monotone_guardrail (header-sweep
# isotonic correction) needs it. Imported on first use; Python caches it.

from core import paths  # noqa: E402
from core.mill_config import SPECS, TARGET_LABEL  # noqa: E402
from views import (  # noqa: E402
    about, atlas, batch, capability, diagnostics, normalizing, optimizer, pass_schedule,
    precipitation, retrain, shadow, simulator, spec_check, surface,
)
from views.sidebar import render_sidebar  # noqa: E402
from views.theme import inject_css  # noqa: E402
from views.ui import header  # noqa: E402


def _dev_reload():
    """Reload the app's own modules on every run, only when HRCM_DEV_RELOAD=1 (local editing).

    Off by default because a reload resets the ``st.cache_*`` stores of the modules it touches.
    """
    if os.environ.get("HRCM_DEV_RELOAD") != "1":
        return
    names = [n for n in sys.modules if n.startswith(("core.", "views."))]
    for name in reversed(names):
        try:
            importlib.reload(sys.modules[name])
        except Exception:
            pass


_dev_reload()

st.set_page_config(
    page_title="Plate Mill & Steckel Mill Prediction Platform",
    page_icon="▦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------------------------------------- main
def main():
    inject_css()
    if os.path.exists(paths.LOGO_PATH):
        try:
            st.logo(paths.LOGO_PATH, size="large")
        except Exception:
            pass
    mill, raw, engine = render_sidebar()

    header(mill, len(TARGET_LABEL[mill]))

    tabs = st.tabs(["Simulator", "Specification check", "Inverse Optimizer", "Response surface",
                    "Precipitation & Solubility", "Capability",
                    "Batch", "Retrain", "Diagnostics", "Atlas", "Shadow", "Pass schedule",
                    "Furnace Normalizing", "About"])
    with tabs[0]:
        simulator.view_simulator(mill, raw, engine)
    with tabs[1]:
        spec_check.view_spec_check(mill, raw, engine)
    with tabs[2]:
        optimizer.view_optimizer(mill, raw, engine, spec_rows=SPECS[mill])
    with tabs[3]:
        surface.view_surface(mill, raw, engine)
    with tabs[4]:
        precipitation.view_precipitation(mill, raw)
    with tabs[5]:
        capability.view_capability(mill, raw, engine)
    with tabs[6]:
        batch.view_batch(mill, engine)
    with tabs[7]:
        retrain.view_retrain(mill)
    with tabs[8]:
        diagnostics.view_diagnostics(mill)
    with tabs[9]:
        atlas.view_atlas(mill, raw)
    with tabs[10]:
        shadow.view_shadow(mill, raw)
    with tabs[11]:
        pass_schedule.view_pass_schedule(mill, raw)
    with tabs[12]:
        normalizing.view_normalizing(mill, raw, engine)
    with tabs[13]:
        about.view_about()


if __name__ == "__main__":
    main()
