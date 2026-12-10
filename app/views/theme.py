"""Palette, chart colours and the page CSS shared by every view."""

import base64

import streamlit as st

from core import paths


INK = "#0b0d10"
MUTED = "#6b7280"
HAIR = "#e5e7eb"
ACCENT = "#1746c8"   # GRP brand blue, taken from the mill mark (assets/grp.png)
PANEL = "#f7f8fa"


def shade(hex_color, factor):
    """Lighter (factor > 0, toward white) or darker (factor < 0, toward black) step of a hex."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    if factor >= 0:
        r, g, b = (round(c + (255 - c) * factor) for c in (r, g, b))
    else:
        r, g, b = (round(c * (1 + factor)) for c in (r, g, b))
    return "#{:02x}{:02x}{:02x}".format(r, g, b)


def rgba(hex_color, alpha):
    """Plotly-friendly rgba() string of a token hex, so chart fills stay on the palette."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# Ordered chart ramp derived from the accent: darker -> base -> lighter.
ACCENT_DARK = shade(ACCENT, -0.45)
ACCENT_RAMP = [ACCENT, shade(ACCENT, 0.30), shade(ACCENT, 0.55),
               shade(ACCENT, 0.75), shade(ACCENT, 0.88)]

# Semantic state tokens, matching the pill colours (#065f46 / #92400e / #991b1b family).
SEMANTIC_OK = "#065f46"
SEMANTIC_WARN = "#92400e"
SEMANTIC_BAD = "#991b1b"
WARN_LINE = "#b45309"    # limit / reference lines on charts
WARN_STAR = "#f59e0b"    # optimal-setpoint marker
BAD_LINE = "#f87171"     # failing-coverage bars on charts

# Multi-series chart palette: neutral + accent ramp + the two semantic counter-hues.
CHART_SERIES = [INK, ACCENT, ACCENT_RAMP[2], ACCENT_RAMP[3], WARN_LINE, SEMANTIC_OK]


def logo_uri():
    try:
        with open(paths.LOGO_PATH, "rb") as fh:
            return "data:image/png;base64," + base64.b64encode(fh.read()).decode()
    except OSError:
        return ""


def inject_css():
    st.markdown("""
<style>
/* type: Inter for labels and JetBrains Mono for numbers, because the instrument's whole
   value is tabular alignment of MPa/°C readouts; the scale is 11/13/15/22/30 px, 11 px floor */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --fs-11: 11px;
    --fs-13: 13px;
    --fs-15: 15px;
    --fs-22: 22px;
    --fs-30: 30px;
    --accent: __ACCENT__;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
.stApp, .stMarkdown, p, label, div[data-baseweb="tab"], div[data-testid="stSidebar"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
code, pre, .mono, [data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
}
.stApp { background: #ffffff; }
.block-container { max-width: 1320px; padding-top: 4.4rem; padding-bottom: 3rem; }

h1, h2, h3, h4 { font-family: 'Inter', sans-serif; color: #0b0d10; letter-spacing: -.02em; }

.kicker { font-size: var(--fs-11); letter-spacing: .18em; text-transform: uppercase; color: var(--accent); font-weight: 600; line-height: 1.6; }
.title { font-size: var(--fs-30); line-height: 1.15; font-weight: 600; margin: .35rem 0 .5rem; letter-spacing: -.03em; color: #0b0d10; }
.lede { font-size: var(--fs-15); color: #4b5563; max-width: 72ch; line-height: 1.62; text-wrap: pretty; }
.hair { height: 1px; background: #e5e7eb; margin: 1.4rem 0 1.2rem; border: 0; }

/* named spacer tokens: .breath = intra-section gap, .break = gap between major sections */
.breath { height: 1rem; }
.break { height: 2rem; }

.section { font-size: var(--fs-11); letter-spacing: .12em; text-transform: uppercase; color: #4b5563;
           font-weight: 600; display: flex; align-items: center; gap: .7rem; margin-bottom: .7rem; }
.section i { flex: 1; height: 1px; background: #e5e7eb; display: block; }

.card { border: 1px solid #e5e7eb; border-radius: 6px; padding: 0 1rem; background: #ffffff; box-shadow: 0 1px 2px rgba(0,0,0,0.02); }
table.ut { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
table.ut th { font-size: var(--fs-11); letter-spacing: .08em; text-transform: uppercase; color: #6b7280;
              font-weight: 600; text-align: right; padding: .75rem .5rem .55rem;
              border-bottom: 1px solid #e5e7eb; background: #fafbfc; }
table.ut th:first-child { text-align: left; padding-left: .25rem; }
table.ut td { padding: .65rem .5rem; border-bottom: 1px solid #f1f2f4; text-align: right;
              vertical-align: middle; font-size: var(--fs-13); color: #0b0d10; }
table.ut td:first-child { text-align: left; padding-left: .25rem; font-weight: 500; }
table.ut tbody tr:hover td { background: #f8fafc; }
table.ut tbody tr:last-child td { border-bottom: 0; }
table.ut tr.grp td { text-align: left; font-size: var(--fs-11); letter-spacing: .12em; text-transform: uppercase;
                     color: var(--accent); font-weight: 600; padding: .9rem .25rem .35rem;
                     border-bottom: 1px solid #e5e7eb; background: #ffffff; }
table.ut tbody tr:first-child.grp td { padding-top: .55rem; }
table.ut td.name { text-align: left; font-size: var(--fs-13); font-weight: 500; color: #0b0d10; }
table.ut td.val { font-family: 'JetBrains Mono', monospace; font-size: var(--fs-15); font-weight: 600; color: #0b0d10; }
table.ut td.alt.muted { color: #6b7280; }
table.ut td.alt { font-family: 'JetBrains Mono', monospace; font-size: var(--fs-13); color: #4b5563; }
table.ut td.val .unit { font-size: var(--fs-11); color: #6b7280; margin-left: .25rem; font-weight: 400; }
table.ut td.rng { font-family: 'JetBrains Mono', monospace; font-size: var(--fs-13); color: #4b5563; }
table.ut td.sub { font-size: var(--fs-13); color: #6b7280; }
table.ut td.flag { width: 110px; text-align: center; }
.card .foot { border-top: 1px solid #e5e7eb; padding: .6rem 0 .7rem; font-size: var(--fs-11); color: #6b7280; }

.pill { display: inline-flex; align-items: center; justify-content: center; font-size: var(--fs-11);
        letter-spacing: .05em; font-weight: 600; text-transform: uppercase; padding: .2rem .55rem;
        border-radius: 4px; white-space: nowrap; line-height: 1.2; }
.pill.ok { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
.pill.warn { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }
.pill.bad { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }
.pill.neutral { background: #f3f4f6; color: #4b5563; border: 1px solid #e5e7eb; }

.tag { display: inline-block; font-size: var(--fs-11); letter-spacing: .06em; text-transform: uppercase;
       padding: .15rem .4rem; border: 1px solid #e5e7eb; color: #4b5563; border-radius: 3px; }

/* facts cell anatomy used by every tab: span label / b mono value / em unit / optional pill */
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0;
         border: 1px solid #e5e7eb; border-radius: 6px; overflow: hidden; background: #ffffff; }
.facts div { padding: .75rem 1rem; border-right: 1px solid #e5e7eb; }
.facts div:last-child { border-right: 0; }
.facts span { display: block; font-size: var(--fs-11); letter-spacing: .08em; text-transform: uppercase;
              color: #6b7280; margin-bottom: .25rem; font-weight: 500; }
.facts b { font-family: 'JetBrains Mono', monospace; font-size: var(--fs-15); font-weight: 600; color: #0b0d10; }
.facts em { font-style: normal; font-size: var(--fs-11); color: #6b7280; margin-left: .25rem; }
.facts div.lead b { font-size: var(--fs-22); }
.facts.facts-text b { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                      font-size: var(--fs-13); font-weight: 600; letter-spacing: 0; }

.note { font-size: var(--fs-13); color: #4b5563; line-height: 1.5; border-left: 2px solid #e5e7eb;
        padding-left: .7rem; margin-top: .6rem; }

/* flat provenance list: plain rows, no card shells */
.prov { margin: .4rem 0 0; padding: 0; list-style: none; border-top: 1px solid #e5e7eb; }
.prov li { padding: .55rem .25rem; border-bottom: 1px solid #e5e7eb; font-size: var(--fs-13);
           color: #4b5563; line-height: 1.55; }
.prov li b { color: #0b0d10; }
.prov li.prov-lead { color: #0b0d10; }

div[data-testid="stSidebar"] { background: #fbfbfc; border-right: 1px solid #e5e7eb; }
div[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
div[data-testid="stSidebar"] h2 { font-size: var(--fs-13); letter-spacing: .1em; text-transform: uppercase; }

.stTabs [data-baseweb="tab-list"] { gap: 1.2rem; border-bottom: 1px solid #e5e7eb; }
.stTabs [data-baseweb="tab"] { font-size: var(--fs-11); letter-spacing: .06em; text-transform: uppercase;
                               color: #6b7280; padding: .5rem 0; font-weight: 500; }
.stTabs [aria-selected="true"] { color: #0b0d10 !important; font-weight: 600; }

div[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace; font-size: var(--fs-22); }
#MainMenu, footer, [data-testid="stAppDeployButton"] { display: none; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stExpandSidebarButton"] { display: flex !important; visibility: visible !important; }

/* narrow screens: keep input text at 16px so iOS Safari does not auto-zoom on focus */
@media (max-width: 640px) {
  [data-testid="stNumberInput"] input,
  [data-testid="stTextInput"] input,
  [data-testid="stTextArea"] textarea { font-size: 16px; }
}
</style>
""".replace("__ACCENT__", ACCENT), unsafe_allow_html=True)
