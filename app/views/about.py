"""About tab."""

import streamlit as st

from views.ui import section


def view_about():
    section("what this is")
    st.markdown("""
A property model for both rolling routes: heavy plate off the roughing and finishing mills with
laminar accelerated cooling, and Steckel mill coil off the reversing mill and runout table. It
answers one operational question, what will this heat certify, from chemistry, drafting and
cooling alone.

Predictions come with the interval their split-conformal calibration implies, not a bare number,
and the scores behind them use `GroupShuffleSplit` on the melt so sister plates from one heat never
straddle the train/test boundary. That is stricter than a row split and it is why the numbers here
are lower than a naive fit would show.
""")

    section("how it is built")
    st.markdown("""
- **Features**: Pickering solid-solution strengthening, Hall–Petch `1/sqrt(t)`, true strain
  `ln(t_slab / t_plate)`, carbon equivalents, `Ar3`, and the finishing-temperature margin above it.
  No raw log dump: every input has a metallurgical definition.
- **Models**: nine families fitted per target (OLS, metallurgical NLR, Ridge, XGBoost, LightGBM,
  CatBoost, stacking and bagged ensembles), selected by melt-held-out leaderboard rather than
  assumption. One caveat to keep visible: the NLR constitutive fit carries five terms (gauge,
  solid solution, CE, header cooling, total strain) and **no finishing-temperature term**, so
  read it for chemistry and gauge effects, not for how the exit temperature moves properties.
- **Post-laminar temperature**: the sidebar estimates it from thickness, finish temperature,
  laminar headers, laminar speed and width (fitted on 17,182 plates; typically within 27 °C, 95 %
  within 50 °C). Speed was logged on few plates, so its effect is small and poorly identified.
  Untick "Auto post-laminar temperature" to type the plant's own reading.
- **Uncertainty**: 95 % intervals from split-conformal calibration on held-out melts, checked
  against melt-grouped bootstrap resampling; both reports ship beside every score.
- **Stack**: Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, Plotly, Streamlit.
""")

    section("status")
    st.markdown("""
**Personal project.** Developed independently as an exploratory modelling study, this project received no
external funding, client backing, or commercial licensing. It is not an official PT Gunung Raja Paksi Tbk
product and has not been reviewed, approved, or endorsed by the company. The underlying dataset is derived
from production logs across the specified process routes; the ranges shown reflect actual historical
rolling parameters, and any values beyond these boundaries represent extrapolation and should be disregarded.
""")

    c1, c2 = st.columns(2)
    c1.markdown("**Code and notebooks**  \n[github.com/daniswaramp/hot-rolling-mechanical-models]"
                "(https://github.com/daniswaramp/hot-rolling-mechanical-models): models, reports and "
                "both executed notebooks. The campaign sheets themselves are not published.")
    c2.markdown("**Author**  \nSulaeman Daniswara Mulya Putera, process and metallurgical engineer, "
                "steel hot rolling. [LinkedIn](https://www.linkedin.com/in/daniswaramp)")
