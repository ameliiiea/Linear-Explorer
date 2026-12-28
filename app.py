import base64
from io import BytesIO
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Linear Explorer", page_icon="◈", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

BG_FILE = "bg.png"
FONT_FILE = "pearl.ttf"
BODY_FONT_FILE = "tommy.otf"
GEO_IMAGE_FILE = "box.png"
MUSIC_FILE = "swan.mp4"
USE_CUSTOM_FONT = True
USE_BODY_FONT = True

TEAM_MEMBERS = [
    {"name": "Fathia Tsabita Ramadhani", "student_id": "004202500111", "photo": "Team1.png"},
    {"name": "Amelia Ayu Safira", "student_id": "004202500112", "photo": "Team2.png"},
    {"name": "Raffa Baihaqi Azzurri", "student_id": "004202500044", "photo": "Team3.png"},
]


def find_font_file(filename: str, enabled: bool = True) -> Path | None:
    if not enabled or not filename:
        return None
    for candidate in (STATIC_DIR / filename, BASE_DIR / filename):
        if candidate.exists():
            return candidate
    return None


def find_bg_file() -> Path | None:
    for candidate in (BASE_DIR / BG_FILE, STATIC_DIR / BG_FILE):
        if candidate.exists():
            return candidate
    return None


def find_music_file() -> Path | None:
    for candidate in (STATIC_DIR / MUSIC_FILE, BASE_DIR / MUSIC_FILE):
        if candidate.exists():
            return candidate
    if STATIC_DIR.exists():
        for ext in ("*.mp4", "*.mp3", "*.m4a", "*.ogg", "*.wav"):
            matches = sorted(STATIC_DIR.glob(ext))
            if matches:
                return matches[0]
    return None


def find_geo_image() -> Path | None:
    for candidate in (BASE_DIR / GEO_IMAGE_FILE, STATIC_DIR / GEO_IMAGE_FILE):
        if candidate.exists():
            return candidate
    return None


def fit_square_photo(path: Path, size: int = 480) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return ImageOps.fit(
        img,
        (size, size),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.25),
    )


def img_to_data_uri(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def font_format_for(path: Path) -> str:
    return {
        ".ttf": "truetype",
        ".otf": "opentype",
        ".woff2": "woff2",
        ".woff": "woff",
    }.get(path.suffix.lower(), "")


def build_font_face_css(font_path: Path | None, family_name: str) -> str:
    if font_path is None:
        return ""
    fmt = font_format_for(font_path)
    fmt_part = f" format('{fmt}')" if fmt else ""
    mime_font = {
        ".ttf": "font/ttf",
        ".otf": "font/otf",
        ".woff2": "font/woff2",
        ".woff": "font/woff",
    }.get(font_path.suffix.lower(), "application/octet-stream")
    try:
        b64_font = base64.b64encode(font_path.read_bytes()).decode("ascii")
    except Exception:
        return ""
    return f"""
    @font-face {{
        font-family: '{family_name}';
        src: url('data:{mime_font};base64,{b64_font}'){fmt_part};
        font-weight: 100 900;
        font-style: normal;
        font-display: swap;
    }}
    """


def mime_for_image(path: Path) -> str:
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(path.suffix.lower(), "image/jpeg")


def fallback_avatar(index: int) -> Image.Image:
    palettes = [
        ((247, 224, 196), (186, 107, 67)),
        ((226, 236, 212), (76, 124, 96)),
        ((245, 214, 206), (166, 82, 86)),
    ]
    bg, fg = palettes[index % len(palettes)]
    yy, xx = np.mgrid[0:220, 0:220]
    cx, cy = 110, 110
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    head = ((xx - cx) ** 2 + (yy - 82) ** 2) <= 34**2
    shoulders = (((xx - cx) / 68) ** 2 + ((yy - 188) / 48) ** 2 <= 1.0) & (yy >= 122)
    mask = (head | shoulders) & (dist <= 108)
    arr = np.zeros((220, 220, 3), dtype=np.uint8)
    arr[:, :] = bg
    arr[mask] = fg
    return Image.fromarray(arr)


def vec_col_latex(vec, is_3d: bool) -> str:
    if is_3d:
        return (
            r"\begin{bmatrix} "
            f"{vec[0]:.2f} \\\\ {vec[1]:.2f} \\\\ {vec[2]:.2f}"
            r" \end{bmatrix}"
        )
    return (
        r"\begin{bmatrix} "
        f"{vec[0]:.2f} \\\\ {vec[1]:.2f}"
        r" \end{bmatrix}"
    )


def vec_col_html(vec, is_3d: bool, stroke_color: str = "#2a1c13") -> str:
    rows = [f"{vec[0]:.2f}", f"{vec[1]:.2f}"]
    if is_3d:
        rows.append(f"{vec[2]:.2f}")
    rows_html = "".join(f"<div style='padding:1px 0;'>{r}</div>" for r in rows)
    h = 56 if is_3d else 40
    bracket_l = (
        f"<svg width='10' height='{h}' viewBox='0 0 10 {h}' style='flex:0 0 10px;'>"
        f"<path d='M9 2 H2 V{h-2} H9' fill='none' stroke='{stroke_color}' stroke-width='2.4' stroke-linecap='square'/>"
        f"</svg>"
    )
    bracket_r = (
        f"<svg width='10' height='{h}' viewBox='0 0 10 {h}' style='flex:0 0 10px;'>"
        f"<path d='M1 2 H8 V{h-2} H1' fill='none' stroke='{stroke_color}' stroke-width='2.4' stroke-linecap='square'/>"
        f"</svg>"
    )
    return (
        "<span style='display:inline-flex;align-items:center;vertical-align:middle;"
        "margin:0 5px;gap:4px;font-weight:800;line-height:1.15;'>"
        f"{bracket_l}"
        f"<span style='display:inline-flex;flex-direction:column;text-align:right;padding:0 2px;'>{rows_html}</span>"
        f"{bracket_r}"
        "</span>"
    )


display_font_path = find_font_file(FONT_FILE, USE_CUSTOM_FONT)
body_font_path = find_font_file(BODY_FONT_FILE, USE_BODY_FONT)
bg_path = find_bg_file()

display_stack = (
    "'ExplorerFont', 'Trebuchet MS', sans-serif"
    if display_font_path is not None
    else "'Trebuchet MS', 'Segoe UI', sans-serif"
)
body_stack = (
    "'ExplorerBodyFont', 'Trebuchet MS', 'Segoe UI', sans-serif"
    if body_font_path is not None
    else "'Trebuchet MS', 'Segoe UI', sans-serif"
)

font_face_css = (
    build_font_face_css(display_font_path, "ExplorerFont")
    + "\n"
    + build_font_face_css(body_font_path, "ExplorerBodyFont")
)

font_apply_css = f"""
    html, body,
    [data-testid='stAppViewContainer'],
    [data-testid='stAppViewContainer'] p,
    [data-testid='stAppViewContainer'] span:not([data-testid='stIconMaterial']):not(.material-symbols-rounded),
    [data-testid='stAppViewContainer'] div:not(.matrix-box):not(.matrix-grid):not(.matrix-meta),
    [data-baseweb='popover'] *:not([data-testid='stIconMaterial']):not(.material-symbols-rounded),
    .stMarkdown, .stText, button, input, select, textarea, label {{
        font-family: {body_stack} !important;
    }}
    [data-testid='stAppViewContainer'] h1 {{
        font-size: 2.8rem !important;
    }}
    [data-testid='stAppViewContainer'] h2 {{
        font-size: 2.2rem !important;
    }}
    [data-testid='stAppViewContainer'] h3 {{
        font-size: 1.8rem !important;
    }}
    header.top-bar a.brand-text,
    .brand-text,
    header.top-bar nav.nav-right a.nav-link,
    .nav-link,
    .team-card .team-name-bubble,
    .team-name-bubble {{
        font-family: {display_stack} !important;
    }}
    .matrix-box, .matrix-box *, code, pre {{
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
    }}
    [data-testid='stIconMaterial'],
    .material-symbols-rounded {{
        font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', sans-serif !important;
    }}
"""

if bg_path is not None:
    b64_bg = base64.b64encode(bg_path.read_bytes()).decode("ascii")
    mime_bg = mime_for_image(bg_path)
    bg_css = f"""
    [data-testid='stAppViewContainer'] {{
        background-image:
            linear-gradient(180deg, rgba(255, 252, 248, 0.30), rgba(248, 242, 234, 0.45)),
            url('data:{mime_bg};base64,{b64_bg}');
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        color: #2a1c13;
    }}
    """
else:
    bg_css = """
    [data-testid='stAppViewContainer'] {
        background: #faf6f0;
        color: #2a1c13;
    }
    """

st.session_state.setdefault("active_page", "Menu")
st.session_state.setdefault("vec_a", (3.0, 4.0))
st.session_state.setdefault("vec_b", (0.0, 1.0))
st.session_state.setdefault("mat_2x2", ((1.0, 0.0), (0.0, 1.0)))
st.session_state.setdefault("music_on", True)

valid_pages = [
    "Menu",
    "Vector Operations",
    "Geometric Transformations",
    "Mini Missions",
    "Team Profiles",
]
qp_page = st.query_params.get("page")
if qp_page in valid_pages:
    st.session_state["active_page"] = qp_page

active_page = st.session_state["active_page"]
is_dark_theme = getattr(getattr(st.context, "theme", None), "type", None) == "dark"

btn_light_css = """
    [data-testid='stBaseButton-secondary'],
    [data-testid='stBaseButton-secondary'] *,
    [data-testid='stBaseButton-primary'],
    [data-testid='stBaseButton-primary'] *,
    [data-testid='stFileUploaderDropzone'] button,
    [data-testid='stFileUploaderDropzone'] button *,
    .stButton button,
    .stButton button * {
        color: #2a1c13 !important;
    }
    .stButton button:disabled,
    .stButton button:disabled * {
        color: rgba(42, 28, 19, 0.5) !important;
    }
"""

btn_dark_css = """
    [data-testid='stBaseButton-secondary'],
    [data-testid='stBaseButton-secondary'] *,
    [data-testid='stBaseButton-primary'],
    [data-testid='stBaseButton-primary'] *,
    [data-testid='stFileUploaderDropzone'] button,
    [data-testid='stFileUploaderDropzone'] button *,
    .stButton button,
    .stButton button * {
        color: #faf6f0 !important;
    }
    .stButton button:disabled,
    .stButton button:disabled * {
        color: rgba(250, 246, 240, 0.65) !important;
    }
"""

btn_color_css = btn_dark_css if is_dark_theme else btn_light_css
st.markdown(
    f"""
    <style>
    @media (max-width: 900px) {{
            .block-container {{
                padding-top: 1rem !important;
                padding-left: 0.9rem !important;
                padding-right: 0.9rem !important;
            }}
            .top-bar {{
                gap: 10px;
                padding: 8px 2px 12px 2px;
            }}
            .brand-text {{
                font-size: 1.9rem !important;
            }}
            .nav-right {{
                gap: 12px;
                margin-left: 0;
                width: 100%;
                overflow-x: auto;
                flex-wrap: nowrap;
                padding-bottom: 4px;
                -webkit-overflow-scrolling: touch;
            }}
            .nav-link {{
                font-size: 0.95rem !important;
                white-space: nowrap;
                flex: 0 0 auto;
            }}
            .kpi-value {{
                font-size: 1.05rem !important;
            }}
        }}
        @media (max-width: 640px) {{
            .brand-text {{
                font-size: 1.55rem !important;
            }}
            [data-testid="stHorizontalBlock"]:has(button[kind="secondary"][key^="mission_tab_"]),
            [data-testid="stHorizontalBlock"]:has([class*="st-key-mission_tab_"]) {{
                flex-wrap: wrap !important;
                gap: 8px !important;
            }}
            [data-testid="stHorizontalBlock"]:has([class*="st-key-mission_tab_"]) > div {{
                flex: 1 1 calc(50% - 8px) !important;
                min-width: calc(50% - 8px) !important;
                max-width: calc(50% - 8px) !important;
            }}
        }}

        {font_face_css}
        {bg_css}
        {font_apply_css}
        {btn_color_css}

        header[data-testid='stHeader'] {{
            background: transparent !important;
            height: 2rem !important;
        }}
        .block-container {{
            padding-top: 1.5rem !important;
            padding-bottom: 3rem !important;
            max-width: 1320px !important;
        }}

        .top-bar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 24px;
            padding: 10px 4px 16px 4px;
            margin-bottom: 14px;
            border-bottom: 1px solid rgba(42, 28, 19, 0.22);
            flex-wrap: wrap;
        }}
        .brand-text {{
            text-decoration: none !important;
            color: #2a1c13 !important;
            font-size: 3rem;
            font-weight: 800;
            letter-spacing: 0.05em;
        }}
        .nav-right {{
            display: flex;
            align-items: center;
            gap: 26px;
            margin-left: auto;
            flex-wrap: wrap;
        }}
        .nav-link {{
            text-decoration: none !important;
            color: #2a1c13 !important;
            font-size: 1.15rem;
            font-weight: 600;
            padding-bottom: 3px;
            border-bottom: 1.5px solid transparent;
            opacity: 0.78;
        }}
        .nav-link:hover {{
            opacity: 1;
            border-bottom-color: rgba(42, 28, 19, 0.45);
        }}
        .nav-link.active {{
            opacity: 1;
            font-weight: 800;
            border-bottom-color: #2a1c13;
        }}

        .team-card {{
            background: #ffffff;
            border: 1.5px solid rgba(42, 28, 19, 0.16);
            border-radius: 18px;
            padding: 16px;
            text-align: center;
            color: #2a1c13;
        }}
        .team-name-bubble {{
            display: inline-block;
            background: #faf6f0;
            border: 1.5px solid rgba(42, 28, 19, 0.22);
            border-radius: 999px;
            padding: 7px 18px;
            margin-bottom: 8px;
            font-size: 1rem;
            font-weight: 800;
            color: #2a1c13;
        }}
        .team-id-badge {{
            display: inline-block;
            background: #f5ede3;
            border: 1px dashed rgba(42, 28, 19, 0.35);
            border-radius: 999px;
            padding: 4px 14px;
            margin-bottom: 14px;
            font-size: 0.85rem;
            font-weight: 700;
            color: #2a1c13;
            letter-spacing: 0.03em;
        }}
        .team-photo {{
            width: 100%;
            aspect-ratio: 1 / 1;
            object-fit: cover;
            object-position: 50% 15%;
            border-radius: 14px;
            display: block;
        }}
        [data-testid='stFileUploaderDropzone'] {{
            padding-left: 10px !important;   /* jarak teks/isi dari kiri kotak */
            padding-right: 20px !important;  /* jarak teks/isi dari kanan kotak */
        }}
        [data-testid='stFileUploaderDropzone'] [data-testid='stIconMaterial'] {{
            display: none !important;
            font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', sans-serif !important;
            font-variant-ligatures: normal !important;
            letter-spacing: normal !important;
        }}
        [data-testid='stFileUploaderDropzone'] button {{
            font-family: 'Trebuchet MS', 'Segoe UI', sans-serif !important;
            letter-spacing: normal !important;
            word-spacing: normal !important;
            white-space: nowrap !important;
        }}

        .inspector-card {{
            background: #ffffff;
            border: 1.5px solid rgba(42, 28, 19, 0.18);
            border-radius: 18px;
            padding: 18px;
            color: #2a1c13;
        }}
        .inspector-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 12px;
        }}
        .inspector-badge {{
            background: #f5ede3;
            border: 1px solid rgba(42, 28, 19, 0.3);
            color: #2a1c13;
            border-radius: 999px;
            padding: 3px 10px;
            font-size: 0.78rem;
            font-weight: 700;
        }}
        .chip-grid {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-bottom: 14px;
        }}
        .param-chip {{
            background: #faf6f0;
            border: 1px solid rgba(42, 28, 19, 0.18);
            border-radius: 8px;
            padding: 5px 9px;
            font-size: 0.78rem;
            color: #2a1c13;
        }}
        .matrix-box {{
            background: #2a1c13;
            color: #fffaf4;
            border-radius: 14px;
            padding: 14px 18px;
        }}
        .matrix-grid {{
            display: grid;
            grid-template-columns: 1fr;
            gap: 6px;
            text-align: center;
            font-size: 0.92rem;
            font-variant-numeric: tabular-nums;
        }}
        .matrix-meta {{
            display: flex;
            justify-content: space-between;
            margin-top: 10px;
            padding-top: 8px;
            border-top: 1px solid rgba(255, 250, 244, 0.2);
            font-size: 0.78rem;
        }}

        [data-testid='stExpander'] {{
            margin-top: 18px !important;
            background: rgba(255, 255, 255, 0.22) !important;
            backdrop-filter: blur(6px) !important;
            -webkit-backdrop-filter: blur(6px) !important;
            border: 1.5px solid rgba(42, 28, 19, 0.22) !important;
            border-radius: 16px !important;
            color: #2a1c13 !important;
        }}
        [data-testid='stExpander'] summary,
        [data-testid='stExpander'] summary *,
        [data-testid='stExpander'] [data-testid='stMarkdownContainer'],
        [data-testid='stExpander'] [data-testid='stMarkdownContainer'] *,
        [data-testid='stExpander'] .katex,
        [data-testid='stExpander'] .katex * {{
            color: #2a1c13 !important;
        }}
        [data-testid='stExpander'] summary {{
            background: rgba(255, 255, 255, 0.35) !important;
            color: #2a1c13 !important;
            border-radius: 14px 14px 0 0 !important;
        }}
        [data-testid='stExpander'] details > div:last-child,
        [data-testid='stExpander'] [data-testid='stExpanderDetails'],
        [data-testid='stExpander'] [data-testid='stExpanderDetails'] > div,
        [data-testid='stExpander'] [data-testid='stLatex'],
        [data-testid='stExpander'] [data-testid='stLatex'] > div,
        [data-testid='stExpander'] .katex-display,
        [data-testid='stExpander'] .katex-display > .katex {{
            background: transparent !important;
            background-color: transparent !important;
            border: none !important;
            box-shadow: none !important;
            color: #2a1c13 !important;
        }}

        [data-testid='stMetricValue'], [data-testid='stMetricLabel'] {{
            color: #2a1c13 !important;
        }}

        .vec-result-box {{
            background: #faf6f0;
            border: 1.5px solid rgba(42, 28, 19, 0.22);
            border-radius: 12px;
            padding: 10px 12px;
            font-weight: 700;
            font-size: 0.92rem;
            color: #2a1c13;
            margin-top: 8px;
        }}
        .step-calc-box {{
            background: rgba(255, 255, 255, 0.22);
            border: 1.5px solid rgba(42, 28, 19, 0.22);
            border-radius: 12px;
            padding: 12px 14px;
            color: #2a1c13;
        }}
        .vec-legend {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px 16px;
            margin-top: 10px;
            padding: 10px 12px;
            background: rgba(255, 255, 255, 0.92);
            border: 1.5px solid rgba(42, 28, 19, 0.16);
            border-radius: 12px;
            font-size: 0.86rem;
            color: #2a1c13;
        }}
        .vec-legend-item {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            font-weight: 600;
        }}
        .vec-swatch {{
            width: 14px;
            height: 14px;
            border-radius: 4px;
            display: inline-block;
        }}
        .kpi-card {{
            background: rgba(255, 255, 255, 0.92);
            border: 1.5px solid rgba(42, 28, 19, 0.16);
            border-radius: 16px;
            padding: 14px 16px;
            color: #2a1c13;
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.8rem;
            opacity: 0.78;
            margin-bottom: 4px;
        }}
        .kpi-value {{
            font-size: 1.25rem;
            font-weight: 800;
        }}
        .kpi-sub {{
            font-size: 0.76rem;
            opacity: 0.75;
            margin-top: 2px;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

nav_items = [
    ("Menu", "?page=Menu"),
    ("Vector Operations", "?page=Vector+Operations"),
    ("Geometric Transformations", "?page=Geometric+Transformations"),
    ("Mini Missions", "?page=Mini+Missions"),
    ("Team Profiles", "?page=Team+Profiles"),
]
links_html = "".join(
    f"<a class='nav-link {'active' if active_page == label else ''}' href='{href}' target='_self'>{label}</a>"
    for label, href in nav_items
)

st.markdown(
    f"""
    <header class='top-bar'>
        <a class='brand-text' href='?page=Menu' target='_self'>Linear Explorer</a>
        <nav class='nav-right'>{links_html}</nav>
    </header>
    """,
    unsafe_allow_html=True,
)

music_path = find_music_file()
if music_path is not None:
    ext = music_path.suffix.lower()
    mime_audio = {
        ".mp4": "video/mp4",
        ".m4a": "audio/mp4",
        ".mp3": "audio/mpeg",
        ".ogg": "audio/ogg",
        ".wav": "audio/wav",
    }.get(ext, "audio/mp4")

    b64_audio = base64.b64encode(music_path.read_bytes()).decode("ascii")
    audio_url = f"data:{mime_audio};base64,{b64_audio}"

    target_gain = 0.35
    src_sig = f"{music_path.name}:{music_path.stat().st_size}:g{target_gain}"

    bgm_js = """
        <script>
    (    function() {
            let rootWin = window.parent;
            try {
                if (window.top && window.top.document && window.top !== window) {
                    rootWin = window.top;
                }
            } catch (_) {
            rootWin = window.parent;
            }
            const doc = rootWin.document;

            const audioId = "linear-explorer-bgm";
            const btnId = "linear-explorer-bgm-btn";
            const muteKey = "linear_explorer_bgm_muted_v2";
            const timeKey = "linear_explorer_bgm_time_v2";
            const srcUrl = "__SRC_URL__";
            const sig = "__SIG__";
            const targetGain = __TARGET_GAIN__;
            const defaultMuted = __DEFAULT_MUTED__;

            let isMuted;
            try {
                const saved = rootWin.localStorage.getItem(muteKey);
                isMuted = saved === null ? defaultMuted : (saved === "true");
            } catch (_) {
                isMuted = Boolean(rootWin.__bgmManualMute);
            }
            rootWin.__bgmManualMute = isMuted;

            let audio = rootWin.__linearExplorerAudio || doc.getElementById(audioId);
            if (!audio) {
                audio = doc.createElement("audio");
                audio.id = audioId;
                audio.loop = true;
                audio.preload = "auto";
                audio.playsInline = true;
                audio.setAttribute("playsinline", "");
                audio.setAttribute("webkit-playsinline", "");
                audio.style.display = "none";
                doc.body.appendChild(audio);
            }
            rootWin.__linearExplorerAudio = audio;

            if (audio.dataset.sig !== sig) {
                audio.dataset.sig = sig;
                audio.src = srcUrl;
                audio.load();
                try {
                    const savedTime = parseFloat(rootWin.sessionStorage.getItem(timeKey) || "0");
                    if (Number.isFinite(savedTime) && savedTime > 0) {
                        audio.currentTime = savedTime;
                    }
                } catch (_) {}
            }
            audio.volume = targetGain;
            audio.muted = isMuted;

            const syncBtn = () => {
                const btn = doc.getElementById(btnId);
                if (!btn) return;
                const isPlaying = !audio.paused && !audio.muted;
                const isOn = !rootWin.__bgmManualMute;
                btn.textContent = isOn ? (isPlaying ? "♪" : "▶") : "✕";
                btn.title = isOn ? (isPlaying ? "Music ON" : "Tap to Play Music") : "Music OFF";
                btn.style.background = isOn ? "#2a1c13" : "#faf6f0";
                btn.style.color = isOn ? "#fffaf4" : "#2a1c13";
            };

            const tryPlay = () => {
                if (rootWin.__bgmManualMute) return;
                audio.muted = false;
                audio.volume = targetGain;
                const p = audio.play();
                if (p && typeof p.then === "function") {
                    p.then(syncBtn).catch(syncBtn);
                } else {
                    syncBtn();
                }
            };

            const existing = doc.querySelectorAll('[id="' + btnId + '"]');
            for (let i = 1; i < existing.length; i++) {
                existing[i].remove();
            }

            let btn = doc.getElementById(btnId);
            if (!btn) {
                btn = doc.createElement("button");
                btn.id = btnId;
                btn.type = "button";
                btn.addEventListener("click", (e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    if (rootWin.__bgmManualMute) {
                        rootWin.__bgmManualMute = false;
                        try { rootWin.localStorage.setItem(muteKey, "false"); } catch (_) {}
                        tryPlay();
                    } else if (audio.paused) {
                        tryPlay();
                    } else {
                        rootWin.__bgmManualMute = true;
                        audio.pause();
                        try { rootWin.localStorage.setItem(muteKey, "true"); } catch (_) {}
                    }
                    syncBtn();
                });
                doc.body.appendChild(btn);
            }

            const w = rootWin.innerWidth || window.innerWidth || 1280;
            const isMobile = w <= 768;
            const isTablet = w > 768 && w <= 1180;
            Object.assign(btn.style, {
                position: "fixed",
                top: isMobile ? "18px" : "18px",
                bottom: "auto",
                right: isMobile ? "55px" : (isTablet ? "55px" : "55px"),
                width: "24px",
                height: "24px",
                borderRadius: "999px",
                border: "1.5px solid rgba(42, 28, 19, 0.35)",
                fontSize: "13px",
                fontWeight: "700",
                cursor: "pointer",
                zIndex: "2147483647",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                boxShadow: "0 2px 6px rgba(0,0,0,0.18)",
            });

            if (!rootWin.__bgmBound) {
                rootWin.__bgmBound = true;
                audio.addEventListener("play", syncBtn);
                audio.addEventListener("pause", syncBtn);
                audio.addEventListener("timeupdate", () => {
                    try { rootWin.sessionStorage.setItem(timeKey, String(audio.currentTime || 0)); } catch (_) {}
                });
                const onGesture = (e) => {
                    if (e && e.target && e.target.id === btnId) return;
                    if (!rootWin.__bgmManualMute && audio.paused) {
                        tryPlay();
                    }
                };
                doc.addEventListener("pointerdown", onGesture, { passive: true });
                doc.addEventListener("touchend", onGesture, { passive: true });
                doc.addEventListener("keydown", onGesture, { passive: true });
            }

            syncBtn();
            if (!rootWin.__bgmManualMute && audio.paused) {
                tryPlay();
            }
        })();
        </script>
    """
    bgm_html = (
        bgm_js.replace("__SRC_URL__", audio_url)
        .replace("__SIG__", src_sig)
        .replace("__TARGET_GAIN__", str(target_gain))
        .replace("__DEFAULT_MUTED__", "false" if st.session_state["music_on"] else "true")
    )
    components.html(bgm_html, height=0, width=0)

if active_page == "Menu":
    st.markdown("### What is Linear Algebra?")
    st.markdown(
        """
        Think of **Linear Algebra** as a *GPS plus a cheat-code toolkit* for direction and space.
        While regular algebra usually chases a single number `x`, here you play with **vectors**
        (arrows with direction and length) and **matrices** (grids of numbers that can spin, stretch,
        flip, or slide things around).

        The best part is it's not just exam material—under the hood, **3D games, camera filters,
        animations, and AI** all run on these same moves.

        Pick a slide in the top-right corner to jump right in:
        - **Vector Operations** — duel 2D/3D arrows: add, subtract, scale, dot, cross, magnitude, angle, and projection.
        - **Geometric Transformations** — watch matrices reshape images in real time (rotate, scale, reflect, shear, translate).
        - **Mini Missions** — quick warm-up challenges to test your intuition and parameters.
        - **Team Profiles** — meet the three people behind this explorer.
        """
    )

elif active_page == "Vector Operations":
    st.session_state.setdefault("vec_a_3d", (3.0, 4.0, 1.0))
    st.session_state.setdefault("vec_b_3d", (0.0, 1.0, 2.0))
    st.session_state.setdefault("vec_k", 2.0)

    ops = [
        "Vector Addition (A + B)",
        "Vector Subtraction (A - B)",
        "Scalar Multiplication (k · A)",
        "Dot Product (A · B)",
        "Cross Product (A × B) [3D]",
        "Vector Magnitude",
        "Angle Between Vectors",
        "Vector Projection (proj_B A)",
    ]

    t1, t2, t3, t4 = st.columns([2.4, 1.0, 0.7, 1.0], vertical_alignment="center")
    with t1:
        op = st.selectbox("Vector Operation", ops, label_visibility="collapsed")
    with t2:
        dim = st.radio("Dimension", ["2D", "3D"], horizontal=True, label_visibility="collapsed")
    with t3:
        if st.button("Reset", width="stretch", key="vec_reset"):
        st.markdown(
            """
            <style>
            div[class*="st-key-vec_reset"] button,
            div[class*="st-key-vec_reset"] button p,
            div[class*="st-key-vec_reset"] button span,
            div[class*="st-key-vec_reset"] button div {
                color: #2a1c13 !important;
            }
            @media (prefers-color-scheme: dark) {
            div[class*="st-key-vec_reset"] button,
            div[class*="st-key-vec_reset"] button p,
            div[class*="st-key-vec_reset"] button span,
            div[class*="st-key-vec_reset"] button div {
                color: #faf6f0 !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
            st.session_state["vec_a"] = (3.0, 4.0)
            st.session_state["vec_b"] = (0.0, 1.0)
            st.session_state["vec_a_3d"] = (3.0, 4.0, 1.0)
            st.session_state["vec_b_3d"] = (0.0, 1.0, 2.0)
            st.session_state["vec_k"] = 2.0
            st.session_state["in_ax"], st.session_state["in_ay"] = 3.0, 4.0
            st.session_state["in_bx"], st.session_state["in_by"] = 0.0, 1.0
            st.rerun()
    with t4:
        st.session_state.setdefault("last_preset", "Presets")
        preset = st.selectbox(
            "Presets",
            ["Presets", "Orthogonal", "Unit Basis", "Opposite"],
            label_visibility="collapsed",
        )
        if preset != st.session_state["last_preset"]:
            st.session_state["last_preset"] = preset
            if preset == "Orthogonal":
                st.session_state["in_ax"], st.session_state["in_ay"] = 3.0, 0.0
                st.session_state["in_bx"], st.session_state["in_by"] = 0.0, 4.0
                st.session_state["vec_a"] = (3.0, 0.0)
                st.session_state["vec_b"] = (0.0, 4.0)
            elif preset == "Unit Basis":
                st.session_state["in_ax"], st.session_state["in_ay"] = 1.0, 0.0
                st.session_state["in_bx"], st.session_state["in_by"] = 0.0, 1.0
                st.session_state["vec_a"] = (1.0, 0.0)
                st.session_state["vec_b"] = (0.0, 1.0)
            elif preset == "Opposite":
                st.session_state["in_ax"], st.session_state["in_ay"] = 3.0, 2.0
                st.session_state["in_bx"], st.session_state["in_by"] = -3.0, -2.0
                st.session_state["vec_a"] = (3.0, 2.0)
                st.session_state["vec_b"] = (-3.0, -2.0)
            st.rerun()

    is_3d = (dim == "3D") or ("Cross" in op)
    c1, c2 = st.columns([1.15, 1.35], gap="large")

    with c1:
        with st.container(border=True):
            a0x, a0y = st.session_state["vec_a"]
            a0z = st.session_state["vec_a_3d"][2]
            norm_a_lbl = np.linalg.norm([a0x, a0y, a0z if is_3d else 0.0])
            st.markdown(f"**Vector A ~ ||A|| = {norm_a_lbl:.2f}**")
            acols = st.columns(3 if is_3d else 2)
            ax = acols[0].number_input("Ax", value=float(a0x), step=0.5, key="in_ax")
            ay = acols[1].number_input("Ay", value=float(a0y), step=0.5, key="in_ay")
            az = acols[2].number_input("Az", value=float(a0z), step=0.5, key="in_az") if is_3d else 0.0

        with st.container(border=True):
            b0x, b0y = st.session_state["vec_b"]
            b0z = st.session_state["vec_b_3d"][2]
            norm_b_lbl = np.linalg.norm([b0x, b0y, b0z if is_3d else 0.0])
            st.markdown(f"**Vector B ~ ||B|| = {norm_b_lbl:.2f}**")
            bcols = st.columns(3 if is_3d else 2)
            bx = bcols[0].number_input("Bx", value=float(b0x), step=0.5, key="in_bx")
            by = bcols[1].number_input("By", value=float(b0y), step=0.5, key="in_by")
            bz = bcols[2].number_input("Bz", value=float(b0z), step=0.5, key="in_bz") if is_3d else 0.0

        with st.container(border=True):
            k = st.slider("Scalar k", -5.0, 5.0, float(st.session_state["vec_k"]), 0.5)
            st.session_state["vec_k"] = k

        st.session_state["vec_a"] = (ax, ay)
        st.session_state["vec_b"] = (bx, by)
        st.session_state["vec_a_3d"] = (ax, ay, az)
        st.session_state["vec_b_3d"] = (bx, by, bz)

        A = np.array([ax, ay, az], dtype=float)
        B = np.array([bx, by, bz], dtype=float)
        norm_a, norm_b = float(np.linalg.norm(A)), float(np.linalg.norm(B))
        dot_ab = float(np.dot(A, B))
        cross_ab = np.cross(A, B)
        denom_b = float(np.dot(B, B))
        proj_ab = (dot_ab / denom_b) * B if denom_b > 1e-9 else np.zeros(3)
        angle_deg = (
            float(np.degrees(np.arccos(np.clip(dot_ab / (norm_a * norm_b), -1.0, 1.0))))
            if norm_a > 1e-9 and norm_b > 1e-9
            else 0.0
        )

        result = None
        label = ""
        if op.startswith("Vector Addition"):
            result, label = A + B, "A + B"
        elif op.startswith("Vector Subtraction"):
            result, label = A - B, "A - B"
        elif op.startswith("Scalar"):
            result, label = k * A, f"{k:g}·A"
        elif op.startswith("Cross"):
            result, label = cross_ab, "A × B"
        elif op.startswith("Vector Projection"):
            result, label = proj_ab, "proj_B(A)"

        if result is not None:
            st.markdown(
                f"<div class='vec-result-box' style='display:flex;align-items:center;gap:6px;'>"
                f"<span>Result: {label} =</span>{vec_col_html(result, is_3d)}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(f"<div class='vec-result-box'>Scalar output: {dot_ab:.2f}</div>", unsafe_allow_html=True)

        result_legend = (
            f"<span class='vec-legend-item'><span class='vec-swatch' style='background:#0284c7;border:1px solid #0284c7;'></span>{label}</span>"
            if result is not None
            else ""
        )
        st.markdown(
            f"""
            <div class='vec-legend'>
                <span class='vec-legend-item'><span class='vec-swatch' style='background:#111111;'></span>Vector A</span>
                <span class='vec-legend-item'><span class='vec-swatch' style='background:#ffffff;border:1.5px solid #2a1c13;'></span>Vector B</span>
                {result_legend}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        with st.container(border=True):
            vh1, vh2, vh3, vh4 = st.columns([2.0, 0.8, 1.2, 0.9], vertical_alignment="center")
            vh1.markdown(f"**{'3D' if is_3d else '2D'} Vector Visualizer**")
            show_grid = vh2.checkbox("Grid", value=True)
            show_para = vh3.checkbox("Parallelogram", value=op.startswith("Vector Addition"))
            show_vals = vh4.checkbox("Values", value=True)

            def vec_plot_label(name, vec, is_3d_mode):
                if is_3d_mode:
                    return f"{name}<br>|{vec[0]:.1f}|<br>|{vec[1]:.1f}|<br>|{vec[2]:.1f}|"
                return f"{name}<br>|{vec[0]:.1f}|<br>|{vec[1]:.1f}|"

            if is_3d:
                fig = go.Figure()

                def add_vec_3d(vec, name, color, edge_color=None, width=6):
                    if edge_color:
                        fig.add_trace(
                            go.Scatter3d(
                                x=[0, vec[0]],
                                y=[0, vec[1]],
                                z=[0, vec[2]],
                                mode="lines",
                                name=name,
                                line=dict(color=edge_color, width=width + 4),
                                showlegend=False,
                                hoverinfo="skip",
                            )
                        )
                    fig.add_trace(
                        go.Scatter3d(
                            x=[0, vec[0]],
                            y=[0, vec[1]],
                            z=[0, vec[2]],
                            mode="lines+markers+text",
                            name=name,
                            line=dict(color=color, width=width),
                            marker=dict(
                                size=4,
                                color=color,
                                line=dict(color=edge_color or color, width=1.8 if edge_color else 0),
                            ),
                            text=["", vec_plot_label(name, vec, True) if show_vals else ""],
                            textposition="top center",
                            hovertemplate=f"{name}: (%{{x:.2f}}, %{{y:.2f}}, %{{z:.2f}})<extra></extra>",
                        )
                    )

                add_vec_3d(A, "Vector A", "#111111", width=6)
                add_vec_3d(B, "Vector B", "#ffffff", edge_color="#2a1c13", width=5)
                if result is not None:
                    add_vec_3d(result, label, "#0284c7", width=7)

                stack = [A, B] + ([result] if result is not None else [])
                lim = max(4.0, float(np.max(np.abs(np.vstack(stack)))) + 1.0)
                fig.update_layout(
                    height=440,
                    margin=dict(l=0, r=0, b=0, t=20),
                    paper_bgcolor="#ffffff",
                    font=dict(color="#2a1c13"),
                    scene=dict(
                        xaxis=dict(
                            range=[-lim, lim],
                            showgrid=show_grid,
                            title=dict(text="X", font=dict(color="#2a1c13")),
                            tickfont=dict(color="#2a1c13"),
                        ),
                        yaxis=dict(
                            range=[-lim, lim],
                            showgrid=show_grid,
                            title=dict(text="Y", font=dict(color="#2a1c13")),
                            tickfont=dict(color="#2a1c13"),
                        ),
                        zaxis=dict(
                            range=[-lim, lim],
                            showgrid=show_grid,
                            title=dict(text="Z", font=dict(color="#2a1c13")),
                            tickfont=dict(color="#2a1c13"),
                        ),
                        aspectmode="cube",
                    ),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color="#2a1c13")),
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "scrollZoom": True})

            else:
                fig = go.Figure()

                if show_para and op.startswith("Vector Addition"):
                    fig.add_trace(
                        go.Scatter(
                            x=[A[0], A[0] + B[0], B[0]],
                            y=[A[1], A[1] + B[1], B[1]],
                            mode="lines",
                            line=dict(color="rgba(42,28,19,0.45)", width=2, dash="dash"),
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )

                def add_vec_2d(vec, name, color, edge_color=None, width=3.5):
                    if edge_color:
                        fig.add_trace(
                            go.Scatter(
                                x=[0, vec[0]],
                                y=[0, vec[1]],
                                mode="lines",
                                name=name,
                                line=dict(color=edge_color, width=width + 3),
                                showlegend=False,
                                hoverinfo="skip",
                            )
                        )
                    marker_cfg = dict(size=[4, 8], color=color)
                    if edge_color:
                        marker_cfg["line"] = dict(color=edge_color, width=2)
                    fig.add_trace(
                        go.Scatter(
                            x=[0, vec[0]],
                            y=[0, vec[1]],
                            mode="lines+markers",
                            name=name,
                            line=dict(color=color, width=width),
                            marker=marker_cfg,
                            hovertemplate=f"{name}: (%{{x:.2f}}, %{{y:.2f}})<extra></extra>",
                        )
                    )
                    if show_vals:
                        txt_color = edge_color or color
                        fig.add_annotation(
                            x=vec[0],
                            y=vec[1],
                            text=vec_plot_label(name, vec, False),
                            showarrow=True,
                            arrowhead=3,
                            arrowsize=1.2,
                            arrowwidth=2,
                            arrowcolor=txt_color,
                            ax=0,
                            ay=-26,
                            font=dict(color=txt_color, size=11),
                        )

                add_vec_2d(A, "A", "#111111", width=3.5)
                add_vec_2d(B, "B", "#ffffff", edge_color="#2a1c13", width=3.5)
                if result is not None:
                    add_vec_2d(result, label, "#0284c7", width=4)

                stack = [A[:2], B[:2]] + ([result[:2]] if result is not None else [])
                lim = max(5.0, float(np.max(np.abs(np.vstack(stack)))) + 1.5)
                fig.update_layout(
                    height=440,
                    margin=dict(l=20, r=20, b=20, t=20),
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    font=dict(color="#2a1c13"),
                    dragmode="pan",
                    xaxis=dict(
                        range=[-lim, lim],
                        showgrid=show_grid,
                        gridcolor="#e7e5e4",
                        zeroline=True,
                        zerolinecolor="#a8a29e",
                        zerolinewidth=1.5,
                        tickfont=dict(color="#2a1c13"),
                        title=dict(font=dict(color="#2a1c13")),
                    ),
                    yaxis=dict(
                        range=[-lim, lim],
                        showgrid=show_grid,
                        gridcolor="#e7e5e4",
                        zeroline=True,
                        zerolinecolor="#a8a29e",
                        zerolinewidth=1.5,
                        tickfont=dict(color="#2a1c13"),
                        title=dict(font=dict(color="#2a1c13")),
                        scaleanchor="x",
                        scaleratio=1,
                    ),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color="#2a1c13")),
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "scrollZoom": True})

    st.write("")
    angle_kind = (
        "Orthogonal (90°)"
        if abs(angle_deg - 90.0) < 0.5
        else ("Acute (cos θ > 0)" if angle_deg < 90.0 else "Obtuse (cos θ < 0)")
    )
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    k1.markdown(f"<div class='kpi-card'><div class='kpi-label'>Vector Magnitudes</div><div class='kpi-value'>||A|| = {norm_a:.2f} | ||B|| = {norm_b:.2f}</div><div class='kpi-sub'>Euclidean norm</div></div>", unsafe_allow_html=True)
    k2.markdown(f"<div class='kpi-card'><div class='kpi-label'>Dot Product</div><div class='kpi-value'>A · B = {dot_ab:.2f}</div><div class='kpi-sub'>{angle_kind}</div></div>", unsafe_allow_html=True)
    k3.markdown(f"<div class='kpi-card'><div class='kpi-label'>Angle Between</div><div class='kpi-value'>θ = {angle_deg:.2f}°</div><div class='kpi-sub'>Degrees</div></div>", unsafe_allow_html=True)
    k4.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Cross Product (3D)</div>"
        f"<div class='kpi-value' style='display:flex;align-items:center;'>{vec_col_html(cross_ab, True)}</div>"
        f"<div class='kpi-sub'>A × B</div></div>",
        unsafe_allow_html=True,
    )

    st.write("")
    with st.expander("Step-by-Step Calculation", expanded=True):
        a_col = vec_col_latex(A, is_3d)
        b_col = vec_col_latex(B, is_3d)
        r_col = vec_col_latex(result, is_3d) if result is not None else ""
        c_col = vec_col_latex(cross_ab, True)

        if op.startswith("Vector Addition"):
            st.latex(rf"\color{{#2a1c13}}{{A + B = {a_col} + {b_col} = {r_col}}}")
        elif op.startswith("Vector Subtraction"):
            st.latex(rf"\color{{#2a1c13}}{{A - B = {a_col} - {b_col} = {r_col}}}")
        elif op.startswith("Scalar"):
            st.latex(rf"\color{{#2a1c13}}{{{k:g} \cdot A = {k:g}\,{a_col} = {r_col}}}")
        elif op.startswith("Dot"):
            st.latex(rf"\color{{#2a1c13}}{{A \cdot B = {a_col} \cdot {b_col} = {dot_ab:.2f}}}")
        elif op.startswith("Cross"):
            st.latex(rf"\color{{#2a1c13}}{{A \times B = {vec_col_latex(A, True)} \times {vec_col_latex(B, True)} = {c_col}}}")
        elif op.startswith("Vector Magnitude"):
            st.latex(rf"\color{{#2a1c13}}{{\|A\| = \left\|{a_col}\right\| = {norm_a:.2f}}}")
            st.latex(rf"\color{{#2a1c13}}{{\|B\| = \left\|{b_col}\right\| = {norm_b:.2f}}}")
        elif op.startswith("Angle"):
            st.latex(
                rf"\color{{#2a1c13}}{{\theta = \arccos\!\left(\frac{{{a_col} \cdot {b_col}}}{{\|A\|\,\|B\|}}\right) = {angle_deg:.2f}^\circ}}"
            )
        elif op.startswith("Vector Projection"):
            st.latex(
                rf"\color{{#2a1c13}}{{\text{{proj}}_B(A) = \frac{{{a_col} \cdot {b_col}}}{{{b_col} \cdot {b_col}}}\,{b_col} = {r_col}}}"
            )

elif active_page == "Geometric Transformations":
    uploaded = st.file_uploader("Upload image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    geo_path = find_geo_image()

    if uploaded is not None:
        orig = ImageOps.fit(
            ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB"),
            (320, 320),
            method=Image.Resampling.LANCZOS,
        )
    elif geo_path is not None:
        orig = ImageOps.fit(
            ImageOps.exif_transpose(Image.open(geo_path)).convert("RGB"),
            (320, 320),
            method=Image.Resampling.LANCZOS,
        )
    else:
        yy, xx = np.mgrid[0:320, 0:320]
        chk = ((xx // 40) + (yy // 40)) % 2 == 0
        orig = Image.fromarray(
            np.stack(
                [
                    np.where(chk, 217, 150),
                    np.where(chk, 148, 92),
                    np.where(chk, 96, 62),
                ],
                axis=-1,
            ).astype(np.uint8)
        )

    t_type = st.selectbox(
        "Transformation",
        ["Rotation", "Scaling", "Reflection", "Shearing", "Translation"],
    )
    angle = sx = sy = shx = shy = tx = ty = 0.0
    axis = "X-axis"

    if t_type == "Rotation":
        angle = st.slider("Angle (°)", -180.0, 180.0, 30.0)
        rad = np.radians(angle)
        M = np.array(
            [
                [np.cos(rad), -np.sin(rad), 0.0],
                [np.sin(rad), np.cos(rad), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        out = orig.rotate(angle, resample=Image.BILINEAR, fillcolor=(255, 255, 255))
    elif t_type == "Scaling":
        sx = st.slider("Scale X", 0.3, 2.5, 1.25, 0.05)
        sy = st.slider("Scale Y", 0.3, 2.5, 1.25, 0.05)
        M = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]])
        w, h = orig.size
        s = orig.resize((max(1, int(w * sx)), max(1, int(h * sy))), Image.BILINEAR)
        out = Image.new("RGB", (w, h), (255, 255, 255))
        out.paste(s, ((w - s.width) // 2, (h - s.height) // 2))
    elif t_type == "Reflection":
        axis = st.selectbox("Axis", ["X-axis", "Y-axis", "y = -x"])
        if axis == "X-axis":
            M = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
            out = orig.transpose(Image.FLIP_TOP_BOTTOM)
        elif axis == "Y-axis":
            M = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            out = orig.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            M = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
            out = orig.transpose(Image.TRANSVERSE)
    elif t_type == "Shearing":
        shx = st.slider("Shear X", -1.0, 1.0, 0.25, 0.05)
        shy = st.slider("Shear Y", -1.0, 1.0, 0.0, 0.05)
        M = np.array([[1.0, shx, 0.0], [shy, 1.0, 0.0], [0.0, 0.0, 1.0]])
        w, h = orig.size
        out = orig.transform(
            (w, h),
            Image.AFFINE,
            (1.0, shx, -0.5 * shx * h, shy, 1.0, -0.5 * shy * w),
            Image.BILINEAR,
            fillcolor=(255, 255, 255),
        )
    else:
        tx = st.slider("Translate X", -140.0, 140.0, 35.0, 5.0)
        ty = st.slider("Translate Y", -140.0, 140.0, -20.0, 5.0)
        M = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])
        w, h = orig.size
        out = orig.transform(
            (w, h),
            Image.AFFINE,
            (1.0, 0.0, -tx, 0.0, 1.0, -ty),
            Image.BILINEAR,
            fillcolor=(255, 255, 255),
        )

    st.session_state["mat_2x2"] = ((float(M[0, 0]), float(M[0, 1])), (float(M[1, 0]), float(M[1, 1])))

    det_2x2 = float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
    trace_2x2 = float(M[0, 0] + M[1, 1])

    param_items = [
        ("Angle", f"{angle:.1f}°"),
        ("Scale", f"{sx:.2f}, {sy:.2f}"),
        ("Axis", axis),
        ("Shear", f"{shx:.2f}, {shy:.2f}"),
        ("Shift", f"{tx:.0f}, {ty:.0f}"),
    ]
    chips_html = "".join(
        f"<div class='param-chip'><strong>{k}:</strong> {v}</div>" for k, v in param_items
    )
    cells_html = "".join(
        f"<div>[{row[0]:6.2f} &nbsp; {row[1]:6.2f} &nbsp; {row[2]:6.2f}]</div>"
        for row in M
    )

    c1, c2, c3 = st.columns([1, 1.15, 1], vertical_alignment="center")
    c1.image(orig, caption="Original Image", width="stretch")
    with c2:
        st.markdown(
            f"""
            <div class='inspector-card'>
                <div class='inspector-header'>
                    <strong>Transformation Inspector</strong>
                    <span class='inspector-badge'>{t_type}</span>
                </div>
                <div class='chip-grid'>{chips_html}</div>
                <div class='matrix-box'>
                    <div class='matrix-grid'>{cells_html}</div>
                    <div class='matrix-meta'>
                        <span>det(2×2) = {det_2x2:.2f}</span>
                        <span>trace = {trace_2x2:.2f}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    c3.image(out, caption="Transformed Image", width="stretch")

elif active_page == "Mini Missions":
    missions = [
        (
            "Classic Length",
            "Given vector A = [3, 4], what is its magnitude ||A||?",
            "Use √(x² + y²) or check A in Vector Operations.",
            "number",
            5.0,
        ),
        (
            "Orthogonal Check",
            "For A = [2, 3] and B = [3, -2], what is the value of A · B?",
            "Multiply matching components and sum them up.",
            "number",
            0.0,
        ),
        (
            "Area Factor",
            "If a 2×2 transformation scales both X and Y by 2, by what factor does the area change?",
            "Area scales by the square of a uniform scale factor, not 2.",
            "number",
            4.0,
        ),
        (
            "Orientation Flip",
            "Which move keeps lengths unchanged but reverses orientation (negative determinant)?",
            "Not a rotation or translation; check the mirror option in Geometric Transformations.",
            "reflect",
            None,
        ),
    ]

    st.session_state.setdefault("unlocked_mission", 0)
    st.session_state.setdefault("completed_missions", set())
    st.session_state.setdefault("active_mission", 0)
    st.session_state.setdefault("mission_feedback", None)

    completed = st.session_state["completed_missions"]
    unlocked = min(st.session_state["unlocked_mission"], len(missions) - 1)
    active_idx = min(st.session_state["active_mission"], unlocked)

    st.progress(
        len(completed) / len(missions),
        text=f"Progress: {len(completed)}/{len(missions)} missions cleared",
    )

    btn_cols = st.columns(len(missions))
    for i, (title, *_rest) in enumerate(missions):
        is_done = i in completed
        is_locked = i > unlocked
        prefix = "✓ " if is_done else ("🔒 " if is_locked else "")
        label = f"{prefix}{i + 1:02d} {title}"
        if btn_cols[i].button(
            label,
            key=f"mission_tab_{i}",
            disabled=is_locked,
            width="stretch",
        ):
            st.session_state["active_mission"] = i
            st.session_state["mission_feedback"] = None
            active_idx = i
            st.rerun()

    title, prompt, hint, mode, target = missions[active_idx]
    st.info(f"**Mission {active_idx + 1:02d} — {title}:** {prompt}")

    ans = st.text_input("Your answer", key=f"ans_{active_idx}")

    c_check, c_hint, c_spacer, c_reset = st.columns([1, 1, 1, 1], vertical_alignment="center")
    check_clicked = c_check.button("Check answer", key=f"check_{active_idx}", width="stretch")
    hint_clicked = c_hint.button("Show hint", key=f"hint_{active_idx}", width="stretch")
    if c_reset.button("Reset progress", key="reset_missions", width="stretch"):
        st.session_state["unlocked_mission"] = 0
        st.session_state["completed_missions"] = set()
        st.session_state["active_mission"] = 0
        st.session_state["mission_feedback"] = None
        st.rerun()

    if check_clicked:
        s = ans.strip().lower().replace(" ", "")
        ok = False
        if s:
            if mode == "number" and target is not None:
                try:
                    val = float(s.replace(",", "."))
                    ok = math.isfinite(val) and abs(val - target) < 0.08
                except ValueError:
                    ok = False
            elif mode == "reflect":
                ok = s in {"reflect", "reflection", "mirror", "flip"}

        if ok:
            completed.add(active_idx)
            st.session_state["completed_missions"] = completed
            if active_idx + 1 < len(missions):
                next_idx = active_idx + 1
                st.session_state["unlocked_mission"] = max(
                    st.session_state["unlocked_mission"], next_idx
                )
                st.session_state["active_mission"] = next_idx
                st.session_state["mission_feedback"] = (
                    "success",
                    f"Correct! Mission {next_idx + 1:02d} unlocked.",
                )
            else:
                st.session_state["mission_feedback"] = (
                    "success",
                    "Correct! All missions completed.",
                )
            st.rerun()
        else:
            st.session_state["mission_feedback"] = (
                "error",
                "Not quite yet. Try again or check the hint.",
            )

    if hint_clicked:
        st.session_state["mission_feedback"] = ("warning", hint)

    feedback = st.session_state.get("mission_feedback")
    if feedback:
        kind, msg = feedback
        if kind == "success":
            st.success(msg)
        elif kind == "warning":
            st.warning(msg)
        else:
            st.error(msg)

else:
    st.markdown("### Team Profiles")
    cols = st.columns(3, gap="large")
    for idx, (col, member) in enumerate(zip(cols, TEAM_MEMBERS)):
        with col:
            photo_name = member.get("photo")
            photo_path = None
            if photo_name:
                for candidate in (BASE_DIR / photo_name, STATIC_DIR / photo_name):
                    if candidate.exists():
                        photo_path = candidate
                        break
            img = fit_square_photo(photo_path, size=480) if photo_path else fallback_avatar(idx)
            uri = img_to_data_uri(img)
            student_id = (member.get("student_id") or "").strip() or "Student ID: —"

            st.markdown(
                f"""
                <div class="team-card">
                    <div class="team-name-bubble">{member["name"]}</div>
                    <div><span class="team-id-badge">{student_id}</span></div>
                    <img class="team-photo" src="{uri}" alt="{member["name"]}" />
                </div>
                """,
                unsafe_allow_html=True,
            )
