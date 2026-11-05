"""
FloodVision UI layer
====================
Design-system injection, small HTML helpers, and the payloads for the interactive
WebGL scene component (assets/scene.js). Every number the payloads carry is computed
from the analysis results. Nothing here changes how an analysis is calculated.
"""

import base64
import html
import io
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image
import streamlit as st

ASSETS_DIR = Path(__file__).parent / "assets"
DATA_MAX_SIDE = 640
HOTSPOT_TOP_PERCENT = 8
HOTSPOT_COUNT = 5
PROFILE_BINS = 96
SPARK_BINS = 28

# The scene's opening threshold: the model's "high" class covers most land in real
# scenes, so the map opens on the score above which the top fifth of land sits.
DEFAULT_THRESHOLD_TOP_SHARE = 20


def _read_asset(name: str) -> str:
    return (ASSETS_DIR / name).read_text(encoding="utf-8")


_scene_component = st.components.v2.component(
    "floodvision_scene",
    html='<div id="fv-root"></div>',
    css=_read_asset("scene.css"),
    js=_read_asset("scene.js"),
)


# ==============================================================================
# RENDERING HELPERS
# ==============================================================================
def inject_theme():
    st.markdown(f"<style>{_read_asset('theme.css')}</style>", unsafe_allow_html=True)


def render_html(html_str: str):
    """Safely render HTML without Markdown indentation bugs."""
    clean_html = "\n".join(line.strip() for line in html_str.splitlines() if line.strip())
    st.markdown(clean_html, unsafe_allow_html=True)


def esc(value) -> str:
    """Escape user-supplied text (filenames, typed locations) before embedding it in HTML."""
    return html.escape(str(value))


def page_header(title: str):
    render_html(f'<div class="page-head"><h1 class="page-title">{title}</h1></div>')


@contextmanager
def panel(key: str, title: str = "", meta: str = ""):
    """A panel with a title tick. Keyed containers give CSS a stable hook."""
    with st.container(key=f"panel_{key}"):
        if title:
            meta_html = f'<span class="panel-meta">{meta}</span>' if meta else ""
            render_html(f'<div class="panel-head"><span class="panel-title">{title}</span>{meta_html}</div>')
        yield


def note(text: str, tone: str = ""):
    render_html(f'<div class="note {tone}">{text}</div>')


def empty_state(title: str, body: str):
    render_html(f'<div class="empty"><div class="empty-title">{title}</div><div class="empty-body">{body}</div></div>')


def stat_grid(tiles):
    """Render (label, value, css_color) tiles in a responsive grid."""
    cells = ""
    for label, value, color in tiles:
        dot = f'<span class="dot" style="background:var(--{color});"></span>' if color else ""
        cells += f'<div class="stat"><div class="stat-label">{dot}{label}</div><div class="stat-val">{value}</div></div>'
    render_html(f'<div class="stat-grid">{cells}</div>')


def kv_list(rows):
    """Render (label, value) rows as a compact definition list."""
    items = "".join(f'<div class="kv-row"><dt>{k}</dt><dd>{v}</dd></div>' for k, v in rows)
    render_html(f'<dl class="kv">{items}</dl>')


def pill(text: str, ready: bool) -> str:
    return f'<span class="pill {"pill-ok" if ready else ""}">{text}</span>'


def risk_breakdown(stats: dict):
    """Stacked bar of how the whole image was classified; doubles as the class legend."""
    total = max(1, stats.get("total_pixels", 0))
    classes = [
        ("Higher risk", "high_risk_pixels", "high"),
        ("Moderate", "moderate_risk_pixels", "moderate"),
        ("Lower risk", "low_risk_pixels", "low"),
        ("Water", "water_pixels", "water"),
        ("No data", "unknown_pixels", "nodata"),
    ]
    segments = ""
    legend = ""
    for name, key, color in classes:
        share = stats.get(key, 0) / total * 100
        if share > 0:
            segments += f'<span title="{name}: {share:.1f}% of image" style="flex:{share:.2f} 1 0; background:var(--{color});"></span>'
            legend += f'<span class="legend-item"><span class="dot" style="background:var(--{color});"></span>{name}</span>'
    render_html(f'<div class="risk-bar" role="img" aria-label="Share of image in each risk class">{segments}</div><div class="legend">{legend}</div>')


# ==============================================================================
# ENCODING
# ==============================================================================
@st.cache_data(max_entries=24, show_spinner=False)
def encode_jpeg(image: np.ndarray, max_side: int = 1400) -> str:
    """Base64-encode an RGB array as a downsized JPEG for embedding in HTML."""
    pil_img = Image.fromarray(image).convert("RGB")
    pil_img.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=88)
    return base64.b64encode(buffer.getvalue()).decode()


def thumbnail(image: np.ndarray, alt: str):
    render_html(f'<img class="thumb" alt="{esc(alt)}" src="data:image/jpeg;base64,{encode_jpeg(image, 720)}">')


def _jpeg_uri(image: np.ndarray) -> str:
    return f"data:image/jpeg;base64,{encode_jpeg(image)}"


def _png_uri(rgb: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Could not encode the scene data layer.")
    return "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode()


def _fit_size(height: int, width: int, max_side: int = DATA_MAX_SIDE):
    scale = min(1.0, max_side / max(height, width))
    return max(1, round(width * scale)), max(1, round(height * scale))


# ==============================================================================
# RISK ANALYSIS DERIVATIVES (all computed from the model's own outputs)
# ==============================================================================
def land_mask(classes: np.ndarray) -> np.ndarray:
    """Pixels holding land: everything except water (class 0) and no data (class 4)."""
    return (classes != 0) & (classes != 4)


def _place_name(u: float, v: float) -> str:
    """Describe a position in the image in plain words, assuming the top of the image is up."""
    row = "North" if v < 1 / 3 else ("South" if v > 2 / 3 else "")
    col = "west" if u < 1 / 3 else ("east" if u > 2 / 3 else "")
    if row and col:
        return f"{row}-{col}"
    if row:
        return f"{row} centre"
    return f"{col.capitalize()} centre" if col else "Centre"


def find_hotspots(rfsi: np.ndarray, classes: np.ndarray, top_percent: float = HOTSPOT_TOP_PERCENT, count: int = HOTSPOT_COUNT) -> List[Dict]:
    """Largest connected land zones within the top scoring share of land."""
    height, width = rfsi.shape
    size = _fit_size(height, width)
    score = cv2.resize(rfsi.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    cls = cv2.resize(classes, size, interpolation=cv2.INTER_NEAREST)
    land = land_mask(cls)
    land_total = int(land.sum())
    if land_total == 0:
        return []

    # Smooth first so a zone is a coherent area rather than a scatter of single pixels.
    sigma = max(size) / 110.0
    smooth = cv2.GaussianBlur(score, (0, 0), sigmaX=sigma)
    cut = np.percentile(smooth[land], 100 - top_percent)
    if smooth[land].max() - smooth[land].min() < 1e-3:
        return []
    mask = ((smooth >= cut) & land).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    order = sorted(range(1, count_labels), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)[:count]
    if not order:
        return []
    largest = float(stats[order[0], cv2.CC_STAT_AREA])
    found = []
    for i in order:
        rows, cols = np.nonzero(labels == i)
        # The point deepest inside the zone, so the marker never lands outside it.
        zone = (labels == i).astype(np.uint8)
        distance = cv2.distanceTransform(zone, cv2.DIST_L2, 3)
        row, col = np.unravel_index(int(np.argmax(distance)), distance.shape)
        u = (float(col) + 0.5) / size[0]
        v = (float(row) + 0.5) / size[1]
        area = float(stats[i, cv2.CC_STAT_AREA])
        found.append({
            "u": round(u, 4),
            "v": round(v, 4),
            "where": _place_name(u, v),
            "score": round(float(score[rows, cols].mean()), 3),
            "area": round(area / land_total * 100.0, 2),
            "rank": round(area / largest, 3),
        })
    return found


def score_profile(rfsi: np.ndarray, classes: np.ndarray, axis: int, bins: int = PROFILE_BINS) -> List[Optional[float]]:
    """Mean land score per strip. axis=0 walks west to east, axis=1 north to south."""
    land = land_mask(classes)
    scores = np.where(land, rfsi, 0.0)
    sum_axis = 0 if axis == 0 else 1
    totals = scores.sum(axis=sum_axis)
    counts = land.sum(axis=sum_axis)
    edges = np.linspace(0, totals.shape[0], bins + 1).astype(int)
    out: List[Optional[float]] = []
    for start, stop in zip(edges[:-1], edges[1:]):
        n = int(counts[start:stop].sum())
        out.append(round(float(totals[start:stop].sum() / n), 3) if n else None)
    return out


def class_shares(classes: np.ndarray, class_id: int, bins: int = SPARK_BINS) -> List[float]:
    """Share of each west-to-east strip of the image that falls in one class."""
    per_column = (classes == class_id).mean(axis=0)
    edges = np.linspace(0, per_column.shape[0], bins + 1).astype(int)
    # An image narrower than the bin count leaves some strips empty; they repeat their column.
    return [round(float(per_column[a:max(b, a + 1)].mean()) * 100.0, 2) for a, b in zip(edges[:-1], edges[1:])]


def default_threshold(hist256: np.ndarray, top_share: float = DEFAULT_THRESHOLD_TOP_SHARE) -> float:
    """The score above which the top `top_share` percent of land sits."""
    total = hist256.sum()
    if total == 0:
        return 0.58
    above = np.cumsum(hist256[::-1])[::-1] / total * 100.0
    idx = np.nonzero(above >= top_share)[0]
    return round(float(idx[-1]) / 255.0, 3) if len(idx) else 0.58


def _risk_data_layer(res: dict):
    """Encode score, smoothed height and class as the R, G and B channels of one PNG."""
    rfsi = res["rfsi_score"].astype(np.float32)
    classes = res["risk_classes"]
    height, width = rfsi.shape
    size = _fit_size(height, width)
    score = np.clip(cv2.resize(rfsi, size, interpolation=cv2.INTER_AREA), 0.0, 1.0)
    cls = cv2.resize(classes, size, interpolation=cv2.INTER_NEAREST)

    land_values = score[land_mask(cls)]
    low = float(land_values.min()) if land_values.size else 0.0
    high = float(land_values.max()) if land_values.size else 1.0

    # Contour field: score smoothed over land only, so threshold lines follow the score
    # itself and do not simply trace every shoreline where water drops out.
    land = land_mask(cls).astype(np.float32)
    sigma = max(size) / 150.0
    weight = cv2.GaussianBlur(land, (0, 0), sigmaX=sigma)
    field = cv2.GaussianBlur(score * land, (0, 0), sigmaX=sigma) / np.maximum(weight, 1e-3)
    field_8bit = np.round(np.clip(field, 0.0, 1.0) * 255).astype(np.uint8)

    # Relief: the same land-only field, sloping down into valleys where there is water.
    relief = np.clip((field - low) / max(high - low, 1e-3), 0.0, 1.0) ** 1.6
    relief *= 0.2 + 0.8 * np.clip(weight, 0.0, 1.0) ** 1.5

    rgb = np.dstack([
        np.round(score * 255).astype(np.uint8),
        np.round(relief * 255).astype(np.uint8),
        (cls * 60).astype(np.uint8),
    ])
    return _png_uri(rgb), _png_uri(np.dstack([field_8bit] * 3))


@st.cache_data(max_entries=8, show_spinner=False)
def _risk_core(run_id: str, _res: dict) -> dict:
    """Cached per analysis run, because the arrays are too large to hash on every rerun."""
    rfsi = _res["rfsi_score"]
    classes = _res["risk_classes"]
    image = _res["original_image"]
    land_values = rfsi[land_mask(classes)]
    has_land = land_values.size > 0
    hist256, _ = np.histogram(land_values, bins=256, range=(0.0, 1.0))
    hist40, _ = np.histogram(land_values, bins=40, range=(0.0, 1.0))
    total = max(1, int(land_values.size))
    score_min = float(land_values.min()) if has_land else 0.0
    score_max = float(land_values.max()) if has_land else 1.0
    data_layer, contour_field = _risk_data_layer(_res)
    return {
        "sig": run_id,
        "a": _jpeg_uri(image),
        "d": data_layer,
        "e": contour_field,
        "overlay_fallback": _jpeg_uri(_res["risk_overlay"]),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "hist256": [int(n) for n in hist256],
        "hist40": [round(float(n) / total, 5) for n in hist40],
        "score_min": round(score_min, 3),
        "score_max": round(score_max, 3),
        "score_mean": round(float(land_values.mean()) if has_land else 0.0, 3),
        "default_th": default_threshold(hist256),
        "slider_min": round(max(0.0, np.floor(score_min * 20) / 20), 2),
        "profile": {"we": score_profile(rfsi, classes, 0), "ns": score_profile(rfsi, classes, 1)},
        "spark": {
            "high": class_shares(classes, 1),
            "moderate": class_shares(classes, 2),
            "low": class_shares(classes, 3),
            "water": class_shares(classes, 0),
        },
        "hotspots": find_hotspots(rfsi, classes),
        "hot_pct": HOTSPOT_TOP_PERCENT,
    }


def _risk_stats(stats: dict) -> dict:
    return {
        "high": stats.get("high_risk_percentage", 0.0),
        "moderate": stats.get("moderate_risk_percentage", 0.0),
        "low": stats.get("low_risk_percentage", 0.0),
        "water": stats.get("water_percentage", 0.0),
        "nodata": stats.get("unknown_percentage", 0.0),
        "high_px": stats.get("high_risk_pixels", 0),
        "moderate_px": stats.get("moderate_risk_pixels", 0),
        "low_px": stats.get("low_risk_pixels", 0),
        "water_px": stats.get("water_pixels", 0),
    }


# ==============================================================================
# MOUNTING
# ==============================================================================
def mount_dashboard(res: dict, *, scene_name, date, source_chip, context, workflows, key="fv_dashboard"):
    """The Home dashboard. Returns the action (page navigation) a click asked for, if any."""
    core = _risk_core(res["run_id"], res)
    payload = {
        **core,
        "kind": "dashboard",
        # Workflow status changes without a new analysis, so it is part of the signature.
        "sig": f"{core['sig']}:{''.join('1' if w['ready'] else '0' for w in workflows)}:{scene_name}:{date}",
        "scene_name": scene_name,
        "date": date,
        "source_chip": source_chip,
        "stats": _risk_stats(res["statistics"]),
        "context": context,
        "workflows": workflows,
    }
    result = _scene_component(data=payload, key=key, on_action_change=lambda: None)
    return result.action


def mount_risk_viewer(res: dict, *, scene_name: str, height: int = 720, key="fv_risk_view"):
    core = _risk_core(res["run_id"], res)
    _scene_component(data={**core, "kind": "risk", "scene_name": scene_name, "height": height}, key=key)


@st.cache_data(max_entries=8, show_spinner=False)
def _compare_core(run_id: str, _image_a: np.ndarray, _image_b: np.ndarray, _layer_r: np.ndarray, _layer_g: Optional[np.ndarray]) -> dict:
    height, width = _image_a.shape[:2]
    size = _fit_size(height, width, 1024)
    red = cv2.resize(_layer_r, size, interpolation=cv2.INTER_NEAREST)
    green = cv2.resize(_layer_g, size, interpolation=cv2.INTER_NEAREST) if _layer_g is not None else np.zeros_like(red)
    data = np.dstack([red, green, np.zeros_like(red)]).astype(np.uint8)
    return {
        "sig": run_id,
        "a": _jpeg_uri(_image_a),
        "b": _jpeg_uri(_image_b),
        "d": _png_uri(data),
        "width": int(width),
        "height": int(height),
    }


def mount_compare_viewer(
    kind: str,
    run_id: str,
    image_a: np.ndarray,
    image_b: np.ndarray,
    layer_r: np.ndarray,
    layer_g: Optional[np.ndarray],
    *,
    label_a: str,
    label_b: str,
    short_a: str,
    short_b: str,
    layer1: str,
    layer2: str,
    height: int = 720,
    key: str = "fv_compare",
):
    """Swipe viewer for cloud removal (kind='cloud') and change detection (kind='change')."""
    core = _compare_core(run_id, image_a, image_b, layer_r, layer_g)
    _scene_component(
        data={
            **core,
            "kind": kind,
            "sig": f"{kind}:{run_id}",
            "label_a": label_a,
            "label_b": label_b,
            "short_a": short_a,
            "short_b": short_b,
            "layer1": layer1,
            "layer2": layer2,
            "height": height,
        },
        key=key,
    )
