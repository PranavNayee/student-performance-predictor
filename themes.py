"""Dashboard themes: colour palettes + the CSS that skins Streamlit with them.

Each theme is a plain dict, so charts (matplotlib) and the page (CSS) share one palette.
"""
from __future__ import annotations

from string import Template

DEFAULT_THEME = "Aurora"

THEMES: dict[str, dict] = {
    "Aurora": {
        "icon": "🌌", "tagline": "Deep indigo with electric cyan", "mode": "dark",
        "bg": "#0a0f1f", "surface": "#0e1530", "card": "#141c3a", "card2": "#1a2347", "border": "#27335f",
        "text": "#eaf0ff", "muted": "#9aa9d6",
        "primary": "#7c5cff", "primary2": "#0891b2", "accent": "#22d3ee", "on_primary": "#ffffff",
        "good": "#34d399", "bad": "#fb7185", "warn": "#fbbf24",
    },
    "Sunset": {
        "icon": "🌇", "tagline": "Warm coral and golden hour", "mode": "dark",
        "bg": "#170d12", "surface": "#1f1219", "card": "#2a1822", "card2": "#34202b", "border": "#4a2d3a",
        "text": "#fff1ea", "muted": "#d1a99b",
        "primary": "#ff6b5a", "primary2": "#ffb347", "accent": "#ffb347", "on_primary": "#2a0f0a",
        "good": "#7ee081", "bad": "#ff5d73", "warn": "#ffd166",
    },
    "Emerald": {
        "icon": "🌿", "tagline": "Forest greens with a lime spark", "mode": "dark",
        "bg": "#06130e", "surface": "#0a1c15", "card": "#0f2a20", "card2": "#143527", "border": "#1f4d3a",
        "text": "#e9fff4", "muted": "#8fc3a9",
        "primary": "#10b981", "primary2": "#a3e635", "accent": "#a3e635", "on_primary": "#04210f",
        "good": "#4ade80", "bad": "#f87171", "warn": "#facc15",
    },
    "Daylight": {
        "icon": "☀️", "tagline": "Clean, bright and easy on paper", "mode": "light",
        "bg": "#f4f6fc", "surface": "#ffffff", "card": "#ffffff", "card2": "#eef1fb", "border": "#dde3f3",
        "text": "#1b2140", "muted": "#5d6b93",
        "primary": "#4f46e5", "primary2": "#0284c7", "accent": "#0ea5e9", "on_primary": "#ffffff",
        "good": "#059669", "bad": "#e11d48", "warn": "#d97706",
    },
}


def rgba(hex_color: str, alpha: float) -> str:
    """'#RRGGBB' -> 'rgba(r, g, b, alpha)'."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


_CSS = Template("""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--bg:$bg;--surface:$surface;--card:$card;--card2:$card2;--border:$border;--text:$text;--muted:$muted;
--primary:$primary;--primary2:$primary2;--accent:$accent;--good:$good;--bad:$bad;--warn:$warn;--on-primary:$on_primary;
--grad:linear-gradient(135deg,$primary,$primary2);}
html,body,.stApp,button,input,textarea{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;}
.stApp{background:radial-gradient(900px 480px at 8% -8%,$p20,transparent 60%),
radial-gradient(800px 420px at 100% 0%,$a14,transparent 55%),var(--bg);color:var(--text);}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"]{background:var(--surface);border-right:1px solid var(--border);}
.block-container{padding-top:2rem;max-width:1200px;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp li,.stApp label,.stApp .stMarkdown,
.stApp [data-testid="stWidgetLabel"] p{color:var(--text);}
.stApp small,.stApp [data-testid="stCaptionContainer"]{color:var(--muted);}
hr{border-color:var(--border)!important;}

/* ---------- hero ---------- */
.hero{position:relative;overflow:hidden;border-radius:24px;padding:34px 38px;margin-bottom:22px;
background:var(--grad);color:var(--on-primary);box-shadow:0 18px 50px $p35;}
.hero:before{content:"";position:absolute;right:-60px;top:-80px;width:300px;height:300px;border-radius:50%;
background:rgba(255,255,255,.16);}
.hero:after{content:"";position:absolute;right:120px;bottom:-110px;width:240px;height:240px;border-radius:50%;
background:rgba(255,255,255,.10);}
.hero h1{margin:0 0 6px 0;font-size:2.1rem;font-weight:800;letter-spacing:-.02em;color:var(--on-primary)!important;position:relative;}
.hero p{margin:0 0 16px 0;font-size:1.02rem;opacity:.92;color:var(--on-primary)!important;position:relative;max-width:640px;}
.pill{display:inline-block;padding:5px 13px;margin:0 8px 6px 0;border-radius:999px;font-size:.78rem;font-weight:600;
background:rgba(255,255,255,.22);color:var(--on-primary);backdrop-filter:blur(4px);position:relative;}

/* ---------- cards ---------- */
.kpi-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:6px 0 18px 0;}
.kpi-grid.five{grid-template-columns:repeat(5,minmax(0,1fr));}
.kpi{background:var(--card);border:1px solid var(--border);border-radius:18px;padding:16px 18px;position:relative;overflow:hidden;
transition:transform .15s ease,box-shadow .15s ease;}
.kpi:hover{transform:translateY(-3px);box-shadow:0 12px 30px $p25;}
.kpi:before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--grad);}
.kpi-icon{font-size:1.25rem;}
.kpi-label{color:var(--muted);font-size:.74rem;font-weight:600;text-transform:uppercase;letter-spacing:.07em;margin-top:4px;}
.kpi-value{color:var(--text);font-size:1.7rem;font-weight:800;line-height:1.15;letter-spacing:-.02em;}
.kpi-sub{color:var(--muted);font-size:.76rem;margin-top:2px;}
.kpi.good:before{background:var(--good);} .kpi.bad:before{background:var(--bad);} .kpi.warn:before{background:var(--warn);}
.section-title{font-size:1.15rem;font-weight:700;margin:10px 0 2px 0;color:var(--text);}
.section-sub{color:var(--muted);font-size:.86rem;margin-bottom:10px;}

/* ---------- prediction banner ---------- */
.banner{border-radius:20px;padding:22px 26px;margin:4px 0 14px 0;border:1px solid var(--border);color:var(--text);}
.banner.pass{background:linear-gradient(135deg,$good22,var(--card));border-color:$good55;}
.banner.fail{background:linear-gradient(135deg,$bad22,var(--card));border-color:$bad55;}
.banner-title{font-size:1.55rem;font-weight:800;letter-spacing:-.01em;}
.banner.pass .banner-title{color:var(--good);} .banner.fail .banner-title{color:var(--bad);}
.banner-sub{color:var(--muted);margin-top:4px;font-size:.95rem;}
.risk{display:inline-block;margin-top:10px;padding:4px 12px;border-radius:999px;font-size:.78rem;font-weight:700;border:1px solid;}
.risk.low{color:var(--good);border-color:$good66;background:$good18;}
.risk.moderate{color:var(--warn);border-color:$warn66;background:$warn18;}
.risk.high,.risk.critical{color:var(--bad);border-color:$bad66;background:$bad18;}

/* ---------- tips ---------- */
.tip{display:flex;gap:14px;align-items:center;background:var(--card);border:1px solid var(--border);border-radius:16px;
padding:13px 16px;margin-bottom:10px;}
.tip-icon{font-size:1.4rem;width:42px;height:42px;display:flex;align-items:center;justify-content:center;border-radius:12px;background:var(--card2);}
.tip-main{flex:1;color:var(--text);font-weight:600;font-size:.94rem;}
.tip-main span{display:block;color:var(--muted);font-weight:500;font-size:.82rem;}
.tip-gain{font-weight:800;color:var(--good);font-size:1.05rem;white-space:nowrap;}
.note{background:var(--card2);border:1px solid var(--border);border-left:4px solid var(--accent);border-radius:12px;
padding:12px 16px;color:var(--text);font-size:.9rem;margin:8px 0 14px 0;}

/* ---------- tables ---------- */
.tbl-wrap{overflow:auto;border:1px solid var(--border);border-radius:16px;max-height:430px;background:var(--card);}
table.tbl{width:100%;border-collapse:collapse;font-size:.87rem;color:var(--text);}
table.tbl th{position:sticky;top:0;background:var(--card2);color:var(--muted);text-transform:uppercase;font-size:.7rem;
letter-spacing:.07em;text-align:left;padding:11px 14px;font-weight:700;}
table.tbl td{padding:9px 14px;border-top:1px solid var(--border);}
table.tbl tr:hover td{background:$p10;}
.b-pass,.b-fail{padding:2px 10px;border-radius:999px;font-weight:700;font-size:.76rem;}
.b-pass{color:var(--good);background:$good18;} .b-fail{color:var(--bad);background:$bad18;}

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"]{gap:6px;background:var(--card);padding:6px;border-radius:16px;border:1px solid var(--border);}
.stTabs [data-baseweb="tab"]{height:auto;padding:9px 18px;border-radius:11px;background:transparent;}
.stTabs [data-baseweb="tab"] p{color:var(--muted);font-weight:600;font-size:.92rem;}
.stTabs [aria-selected="true"]{background:var(--grad)!important;}
.stTabs [aria-selected="true"] p{color:var(--on-primary)!important;}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none;}
.stTabs [data-baseweb="tab-panel"]{padding-top:18px;}

/* ---------- widgets ---------- */
.stButton>button,.stDownloadButton>button{background:var(--grad);color:var(--on-primary);border:0;border-radius:12px;
font-weight:700;padding:.55rem 1.1rem;transition:transform .12s ease,box-shadow .12s ease;}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-2px);box-shadow:0 8px 22px $p35;color:var(--on-primary);border:0;}
.stButton>button p,.stDownloadButton>button p{color:var(--on-primary)!important;}
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="base-input"],textarea{background:var(--card2)!important;
border-color:var(--border)!important;color:var(--text)!important;}
input,textarea{color:var(--text)!important;}
[data-baseweb="popover"] [role="listbox"],[data-baseweb="popover"] ul,[data-baseweb="menu"]{background:var(--card)!important;}
[data-baseweb="popover"] li,[data-baseweb="popover"] li *{color:var(--text)!important;}
[data-baseweb="popover"] li:hover{background:var(--card2)!important;}
[data-baseweb="tag"]{background:var(--primary)!important;} [data-baseweb="tag"] span{color:var(--on-primary)!important;}
[data-testid="stSlider"] [role="slider"]{background:var(--primary)!important;box-shadow:0 0 0 4px $p35;}
[data-testid="stSlider"] [data-testid="stTickBarMin"],[data-testid="stSlider"] [data-testid="stTickBarMax"],
[data-testid="stSlider"] [data-testid="stThumbValue"]{color:var(--muted)!important;}
[data-testid="stFileUploaderDropzone"]{background:var(--card2);border:1px dashed var(--border);border-radius:14px;}
[data-testid="stFileUploaderDropzone"] *{color:var(--muted)!important;}
[data-testid="stFileUploaderDropzone"] button{background:var(--card)!important;color:var(--text)!important;border:1px solid var(--border);}
[data-testid="stFileUploaderDropzone"] button p{color:var(--text)!important;}
[data-testid="stAlert"]{border-radius:14px;}
[data-testid="stImage"] img,[data-testid="stPyplot"] img,.stPyplot img{border-radius:18px;border:1px solid var(--border);}

/* ---------- sidebar ---------- */
.brand{display:flex;align-items:center;gap:12px;margin-bottom:14px;}
.brand-logo{width:44px;height:44px;border-radius:14px;background:var(--grad);display:flex;align-items:center;justify-content:center;font-size:1.4rem;}
.brand-name{font-weight:800;color:var(--text);line-height:1.1;font-size:1.05rem;}
.brand-sub{color:var(--muted);font-size:.74rem;}
.swatches{display:flex;gap:6px;margin:6px 0 4px 0;}
.swatch{flex:1;height:22px;border-radius:7px;border:1px solid var(--border);}
.side-card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:12px 14px;margin:10px 0;color:var(--text);font-size:.84rem;}
.side-card b{color:var(--accent);}
.footer{text-align:center;color:var(--muted);font-size:.78rem;margin-top:34px;padding-top:14px;border-top:1px solid var(--border);}

@media (max-width:900px){.kpi-grid,.kpi-grid.five{grid-template-columns:repeat(2,minmax(0,1fr));}
.hero{padding:24px 22px;}.hero h1{font-size:1.55rem;}}
""")


def build_css(theme: dict) -> str:
    """Return a ``<style>`` block that applies ``theme`` to the Streamlit page."""
    t = dict(theme)
    t.update(
        p10=rgba(theme["primary"], 0.10), p20=rgba(theme["primary"], 0.20),
        p25=rgba(theme["primary"], 0.25), p35=rgba(theme["primary"], 0.35),
        a14=rgba(theme["accent"], 0.14),
        good18=rgba(theme["good"], 0.18), good22=rgba(theme["good"], 0.22),
        good55=rgba(theme["good"], 0.55), good66=rgba(theme["good"], 0.66),
        bad18=rgba(theme["bad"], 0.18), bad22=rgba(theme["bad"], 0.22),
        bad55=rgba(theme["bad"], 0.55), bad66=rgba(theme["bad"], 0.66),
        warn18=rgba(theme["warn"], 0.18), warn66=rgba(theme["warn"], 0.66),
    )
    css = " ".join(line.strip() for line in _CSS.safe_substitute(t).splitlines() if line.strip())
    return "<style>" + css + "</style>"
