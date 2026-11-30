"""Colour roles for the dashboard, in light and dark mode.

Every chart colour does one job:
  - ACCENT (blue): the series the story is about (usually the term premium)
  - SECOND (aqua): the one comparison series, when a chart needs two identities. Blue and aqua
    pass the colour-blindness checks in both modes (CVD Delta E 23 light / 20 dark); aqua sits
    below 3:1 contrast on the light surface, so it is always direct-labelled
  - CONTEXT (grey, the muted ink): series that give context but aren't the point (expected rates beside the
    term premium, the control group beside the meetings)
  - INK: totals and text
Blue and violet were rejected: they collapse for deuteranopes (Delta E 4.5).
Charts are built with the LIGHT values; the page swaps each one for its DARK twin in dark mode,
so every colour used in a figure must come from LIGHT.
"""

LIGHT = {
    "surface": "#ffffff", "page": "#f3f4f6", "ink": "#0f141b", "ink2": "#4a5361", "muted": "#7b8391",
    "grid": "#e6e8ec", "axis": "#c5cad3", "border": "rgba(15,20,27,0.13)",
    "accent": "#2a78d6", "accent_band": "rgba(42,120,214,0.12)", "accent_soft": "#cde2fb", "accent_mid": "#86b5ec",
    "second": "#1baf7a", "second_band": "rgba(27,175,122,0.12)",
    "context_band": "rgba(123,131,145,0.14)", "context_soft": "#d7dae0",
    "good": "#0ca30c", "good_text": "#006300", "bad": "#d03b3b",
}
DARK = {
    "surface": "#12171f", "page": "#0a0d12", "ink": "#e9ecf1", "ink2": "#aab2bf", "muted": "#7c8493",
    "grid": "#232a35", "axis": "#323a47", "border": "rgba(255,255,255,0.11)",
    "accent": "#3987e5", "accent_band": "rgba(57,135,229,0.16)", "accent_soft": "#184f95", "accent_mid": "#2a62a8",
    "second": "#199e70", "second_band": "rgba(25,158,112,0.16)",
    "context_band": "rgba(124,132,147,0.16)", "context_soft": "#3a414d",
    "good": "#0ca30c", "good_text": "#0ca30c", "bad": "#d03b3b",
}
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
MONO = 'ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace'

# light -> dark, for the page's chart re-theming (only colours that differ)
SWAP = {LIGHT[k]: DARK[k] for k in LIGHT if LIGHT[k] != DARK[k]}
assert len(set(LIGHT.values())) == len(LIGHT), "light colours must be unique so the swap is unambiguous"
