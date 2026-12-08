"""
app.py
------
CADVision – AI Component Inspection
Streamlit industrial quality inspection dashboard for comparing CAD renders
against real physical part photographs.
"""

import csv
import html
import io
import os
from typing import Optional
import cv2
import streamlit as st
from PIL import Image

from preprocessing import (
    load_image_bgr,
    load_mask_array,
    parse_part_mapping,
    extract_label_map,
    extract_visible_components,
)
from detection import align_cad_to_real, inspect_components
from visualization import render_highlighted_image, bgr_to_rgb


# ---------------------------------------------------------------------------
# Page Configuration & Industrial White / Dark Blue Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CADVision – AI Component Inspection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #F4F7FB;
        color: #0F2942;
    }
    section[data-testid="stSidebar"] {
        background-color: #0B2545;
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"],
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
        color: #0F2942 !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #0F2942 !important;
    }
    .header-banner {
        background: linear-gradient(135deg, #0B2545 0%, #13315C 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.8rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
        border-left: 6px solid #3B82F6;
        box-shadow: 0 4px 12px rgba(11, 37, 69, 0.12);
    }
    .header-banner h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .header-banner p {
        margin: 0.35rem 0 0 0;
        color: #CBD5E1;
        font-size: 0.96rem;
    }
    .metric-card {
        background-color: #FFFFFF;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 6px rgba(15, 41, 66, 0.05);
        text-align: center;
    }
    .metric-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .metric-value {
        font-size: 2.1rem;
        font-weight: 700;
        margin-top: 0.25rem;
    }
    .card-total { border-top: 4px solid #1E3A8A; }
    .card-total .metric-value { color: #0B2545; }
    .card-present { border-top: 4px solid #16A34A; }
    .card-present .metric-value { color: #16A34A; }
    .card-absent { border-top: 4px solid #DC2626; }
    .card-absent .metric-value { color: #DC2626; }
    .card-uncertain { border-top: 4px solid #EAB308; }
    .card-uncertain .metric-value { color: #CA8A04; }

    .section-heading {
        color: #0B2545;
        font-size: 1.25rem;
        font-weight: 700;
        margin-top: 1.2rem;
        margin-bottom: 0.6rem;
        padding-bottom: 0.3rem;
        border-bottom: 2px solid #CBD5E1;
    }
    .missing-card {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 5px solid #DC2626;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        color: #7F1D1D;
    }
    .legend-bar {
        display: flex;
        gap: 1.5rem;
        background: #FFFFFF;
        padding: 0.6rem 1rem;
        border-radius: 8px;
        border: 1px solid #E2E8F0;
        margin-bottom: 0.8rem;
        font-size: 0.9rem;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"] {
        background-color: #0B2545;
        color: #FFFFFF;
        border: none;
        padding: 0.65rem 1.5rem;
        font-weight: 700;
        font-size: 1rem;
        border-radius: 8px;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sample Dataset Discovery
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_data")

SAMPLE_PRESETS = {
    "Custom Upload (Use Sidebar Uploaders)": None,
    "TestCase 1 — Real Box (All Present: BG_00.png)": {
        "cad": os.path.join(SAMPLE_DIR, "FG_00.png"),
        "real": os.path.join(SAMPLE_DIR, "BG_00.png"),
        "mask": os.path.join(SAMPLE_DIR, "Mask_00_00.bmp"),
        "json": os.path.join(SAMPLE_DIR, "0000.json"),
    },
    "TestCase 1 — Missing Top-Right Bolt & Washer (BG_00_TestImage.png)": {
        "cad": os.path.join(SAMPLE_DIR, "FG_00.png"),
        "real": os.path.join(SAMPLE_DIR, "BG_00_TestImage.png"),
        "mask": os.path.join(SAMPLE_DIR, "Mask_00_00.bmp"),
        "json": os.path.join(SAMPLE_DIR, "0000.json"),
    },
    "TestCase 1 — Rotated Bolt Test (BG_00_TestImage2.png)": {
        "cad": os.path.join(SAMPLE_DIR, "FG_00.png"),
        "real": os.path.join(SAMPLE_DIR, "BG_00_TestImage2.png"),
        "mask": os.path.join(SAMPLE_DIR, "Mask_00_00.bmp"),
        "json": os.path.join(SAMPLE_DIR, "0000.json"),
    },
    "TestCase 1 — Occluded/Corrupted Bolt (BG_00_TestImage3.png)": {
        "cad": os.path.join(SAMPLE_DIR, "FG_00.png"),
        "real": os.path.join(SAMPLE_DIR, "BG_00_TestImage3.png"),
        "mask": os.path.join(SAMPLE_DIR, "Mask_00_00.bmp"),
        "json": os.path.join(SAMPLE_DIR, "0000.json"),
    },
    "TestCase 2 — Side Cover Missing 2 Bolts (TestCase2/BG_00.png)": {
        "cad": os.path.join(SAMPLE_DIR, "TestCase2", "FG_00.png"),
        "real": os.path.join(SAMPLE_DIR, "TestCase2", "BG_00.png"),
        "mask": os.path.join(SAMPLE_DIR, "TestCase2", "Mask_00_00.bmp"),
        "json": os.path.join(SAMPLE_DIR, "TestCase2", "0000.json"),
    },
}


def encode_png_bytes(rgb_array) -> bytes:
    """Encode an RGB numpy image to PNG bytes for Streamlit download."""
    buf = io.BytesIO()
    Image.fromarray(rgb_array).save(buf, format="PNG")
    return buf.getvalue()


def build_report_csv(results) -> bytes:
    """Build a UTF-8 CSV inspection report using Python's built-in csv module."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Part Name",
        "Stencil Value",
        "Status",
        "Confidence (%)",
        "Edge Recall",
        "Gradient Similarity",
        "Details",
    ])
    for r in results:
        writer.writerow([
            r["name"],
            r["pixel_value"],
            r["status"],
            r["confidence"],
            r["edge_recall"],
            r["grad_similarity"],
            r["reason"],
        ])
    return buf.getvalue().encode("utf-8")


def render_inspection_table_html(sorted_results) -> str:
    """Render a clean industrial HTML table with Green/Red/Yellow status badges."""
    badge_styles = {
        "Present": "background:#DCFCE7; color:#166534; border:1px solid #86EFAC;",
        "Absent": "background:#FEE2E2; color:#991B1B; border:1px solid #FCA5A5;",
        "Uncertain": "background:#FEF9C3; color:#854D0E; border:1px solid #FDE047;",
    }
    rows_html = []
    for r in sorted_results:
        badge_css = badge_styles.get(r["status"], badge_styles["Uncertain"])
        part_name = html.escape(str(r["name"]))
        status_text = html.escape(str(r["status"]))
        conf_val = float(r["confidence"])
        bar_color = (
            "#16A34A" if r["status"] == "Present"
            else ("#DC2626" if r["status"] == "Absent" else "#CA8A04")
        )
        rows_html.append(
            f"<tr>"
            f"<td style='padding:10px 14px; border-bottom:1px solid #E2E8F0; font-weight:600; color:#0F2942;'>{part_name}</td>"
            f"<td style='padding:10px 14px; border-bottom:1px solid #E2E8F0;'>"
            f"<span style='display:inline-block; padding:3px 10px; border-radius:999px; font-size:0.85rem; font-weight:700; {badge_css}'>{status_text}</span>"
            f"</td>"
            f"<td style='padding:10px 14px; border-bottom:1px solid #E2E8F0; min-width:160px;'>"
            f"<div style='display:flex; align-items:center; gap:10px;'>"
            f"<div style='flex:1; background:#E2E8F0; height:8px; border-radius:4px; overflow:hidden;'>"
            f"<div style='width:{conf_val:.1f}%; background:{bar_color}; height:100%;'></div>"
            f"</div>"
            f"<span style='font-weight:700; color:#0F2942; width:52px; text-align:right;'>{conf_val:.1f}%</span>"
            f"</div></td>"
            f"</tr>"
        )
    return (
        "<div style='background:#FFFFFF; border:1px solid #CBD5E1; border-radius:10px; overflow:hidden; box-shadow:0 2px 6px rgba(15,41,66,0.05);'>"
        "<table style='width:100%; border-collapse:collapse; font-family:sans-serif;'>"
        "<thead><tr style='background:#0B2545; color:#FFFFFF; text-align:left;'>"
        "<th style='padding:12px 14px;'>Part Name</th>"
        "<th style='padding:12px 14px;'>Status</th>"
        "<th style='padding:12px 14px;'>Confidence</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )


# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="header-banner">
        <h1>CADVision – AI Component Inspection</h1>
        <p>Automated CAD-vs-Real Visual Quality Inspection System &bull; Classical Computer Vision &amp; Image Registration</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Inspection Inputs")
    cad_upload = st.file_uploader("Upload CAD Image", type=["png", "jpg", "jpeg", "bmp"])
    real_upload = st.file_uploader("Upload Real Image", type=["png", "jpg", "jpeg", "bmp"])
    mask_upload = st.file_uploader("Upload Mask Image", type=["png", "bmp", "tif", "tiff"])
    json_upload = st.file_uploader("Upload JSON File", type=["json"])

    st.markdown("---")
    st.markdown("### Sample Dataset")
    available_presets = [
        name for name, paths in SAMPLE_PRESETS.items()
        if paths is None or all(os.path.exists(p) for p in paths.values())
    ]
    selected_preset = st.selectbox(
        "Load a provided sample case (optional)",
        options=available_presets,
        index=0,
    )

    st.markdown("---")
    st.markdown("### Display Options")
    show_present_labels = st.checkbox("Show labels on Present parts", value=False)

# Resolve active inputs (uploaded files override sample preset if all 4 uploaded)
preset_paths: Optional[dict] = SAMPLE_PRESETS.get(selected_preset)
has_all_uploads = all(x is not None for x in (cad_upload, real_upload, mask_upload, json_upload))

if has_all_uploads:
    cad_source, real_source, mask_source, json_source = cad_upload, real_upload, mask_upload, json_upload
    dataset_key = f"upload:{cad_upload.name}:{real_upload.name}:{mask_upload.name}:{json_upload.name}"
elif preset_paths is not None:
    cad_source = preset_paths["cad"]
    real_source = preset_paths["real"]
    mask_source = preset_paths["mask"]
    json_source = preset_paths["json"]
    dataset_key = f"preset:{selected_preset}"
else:
    cad_source = real_source = mask_source = json_source = None
    dataset_key = None

# Reset cached inspection if user switches inputs
if st.session_state.get("last_dataset_key") != dataset_key:
    st.session_state.pop("inspection_output", None)
    st.session_state["last_dataset_key"] = dataset_key

# ---------------------------------------------------------------------------
# Main Dashboard: Input Preview & RUN INSPECTION
# ---------------------------------------------------------------------------
if cad_source is None:
    st.info(
        "Upload the **CAD Image**, **Real Image**, **Mask Image**, and **JSON File** in the sidebar, "
        "or choose a sample case under **Sample Dataset** to begin inspection."
    )
    st.stop()

try:
    cad_bgr = load_image_bgr(cad_source)
    real_bgr = load_image_bgr(real_source)
except Exception as exc:
    st.error(f"Failed to load input images: {exc}")
    st.stop()

st.markdown('<div class="section-heading">1. Input Images</div>', unsafe_allow_html=True)
col_in1, col_in2 = st.columns(2)
with col_in1:
    st.image(bgr_to_rgb(cad_bgr), caption="Digital CAD Reference Image", use_container_width=True)
with col_in2:
    st.image(bgr_to_rgb(real_bgr), caption="Real Physical Photograph", use_container_width=True)

# Centered primary RUN INSPECTION button
btn_col1, btn_col2, btn_col3 = st.columns([2, 1, 2])
with btn_col2:
    run_clicked = st.button("RUN INSPECTION", type="primary", use_container_width=True)

if run_clicked:
    with st.spinner("Aligning CAD model to real photograph and inspecting components..."):
        try:
            mask_raw = load_mask_array(mask_source)
            parts_mapping = parse_part_mapping(json_source)
            expected_vals = [p["pixel_value"] for p in parts_mapping]
            label_map = extract_label_map(mask_raw, expected_vals)

            # Ensure label_map dimensions match CAD image dimensions
            if label_map.shape[:2] != cad_bgr.shape[:2]:
                label_map = cv2.resize(
                    label_map,
                    (cad_bgr.shape[1], cad_bgr.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            visible_components, occluded_components = extract_visible_components(label_map, parts_mapping)
            if not visible_components:
                st.error("No visible components found matching JSON pixel values in the mask.")
                st.stop()

            fg_mask = (label_map > 0).astype("uint8")
            alignment = align_cad_to_real(cad_bgr, real_bgr, fg_mask)
            results, warped_label_map = inspect_components(
                cad_bgr, real_bgr, label_map, visible_components, alignment
            )

            st.session_state["inspection_output"] = {
                "results": results,
                "occluded": occluded_components,
                "alignment": alignment,
                "label_map": label_map,
                "warped_label_map": warped_label_map,
            }
        except Exception as exc:
            st.error(f"Inspection failed: {exc}")
            st.stop()

# ---------------------------------------------------------------------------
# Render Inspection Results (when available)
# ---------------------------------------------------------------------------
output = st.session_state.get("inspection_output")
if output is None:
    st.stop()

results = output["results"]
occluded = output["occluded"]
alignment = output["alignment"]
label_map = output["label_map"]
warped_label_map = output["warped_label_map"]

total_count = len(results)
present_list = [r for r in results if r["status"] == "Present"]
absent_list = [r for r in results if r["status"] == "Absent"]
uncertain_list = [r for r in results if r["status"] == "Uncertain"]

# Alignment diagnostic status
if alignment["aligned"]:
    st.success(
        f"**Alignment Status:** {alignment['message']} "
        f"*(Method: {alignment['method']})*"
    )
else:
    st.warning(
        f"**Alignment Warning:** {alignment['message']} "
        f"*(Method: {alignment['method']})*"
    )

# Summary KPI Cards
st.markdown('<div class="section-heading">2. Inspection Summary</div>', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f'<div class="metric-card card-total"><div class="metric-label">Total Components</div>'
        f'<div class="metric-value">{total_count}</div></div>',
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f'<div class="metric-card card-present"><div class="metric-label">Detected (Present)</div>'
        f'<div class="metric-value">{len(present_list)}</div></div>',
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f'<div class="metric-card card-absent"><div class="metric-label">Missing (Absent)</div>'
        f'<div class="metric-value">{len(absent_list)}</div></div>',
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f'<div class="metric-card card-uncertain"><div class="metric-label">Uncertain</div>'
        f'<div class="metric-value">{len(uncertain_list)}</div></div>',
        unsafe_allow_html=True,
    )

if occluded:
    st.caption(
        f"Note: {len(occluded)} additional CAD parts listed in the JSON are occluded / not visible "
        "from this camera viewpoint and are excluded from front-view inspection."
    )

# Highlighted CAD and Real Images
st.markdown('<div class="section-heading">3. Highlighted Inspection Visuals</div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="legend-bar">
        <span style="color:#16A34A;">&#9632; GREEN = Present Component</span>
        <span style="color:#DC2626;">&#9632; RED = Missing Component</span>
        <span style="color:#CA8A04;">&#9632; YELLOW = Uncertain Component</span>
    </div>
    """,
    unsafe_allow_html=True,
)

cad_highlighted_bgr = render_highlighted_image(
    cad_bgr, label_map, results, show_present_labels=show_present_labels
)
real_highlighted_bgr = render_highlighted_image(
    real_bgr, warped_label_map, results, show_present_labels=show_present_labels
)
cad_highlighted_rgb = bgr_to_rgb(cad_highlighted_bgr)
real_highlighted_rgb = bgr_to_rgb(real_highlighted_bgr)

vis_col1, vis_col2 = st.columns(2)
with vis_col1:
    st.image(cad_highlighted_rgb, caption="Highlighted CAD Reference", use_container_width=True)
with vis_col2:
    st.image(real_highlighted_rgb, caption="Highlighted Real Photograph", use_container_width=True)

# Missing Components Section
st.markdown('<div class="section-heading">4. Missing Components</div>', unsafe_allow_html=True)
if absent_list:
    for item in absent_list:
        st.markdown(
            f'<div class="missing-card"><strong>MISSING:</strong> {item["name"]} '
            f'&nbsp;|&nbsp; Confidence: <strong>{item["confidence"]:.1f}%</strong> '
            f'&nbsp;|&nbsp; <span style="font-size:0.9em;">{item["reason"]}</span></div>',
            unsafe_allow_html=True,
        )
elif not alignment["aligned"]:
    st.warning("No missing parts confirmed because CAD-to-Real alignment was unreliable.")
else:
    st.success("All visible CAD components were detected in the real photograph.")

# Component-wise Inspection Table
st.markdown('<div class="section-heading">5. Component-Wise Inspection Report</div>', unsafe_allow_html=True)

# Sort so Absent & Uncertain items appear cleanly at the top for quick QA review
status_order = {"Absent": 0, "Uncertain": 1, "Present": 2}
sorted_results = sorted(results, key=lambda r: (status_order.get(r["status"], 9), r["name"]))
st.markdown(render_inspection_table_html(sorted_results), unsafe_allow_html=True)

if occluded:
    with st.expander(f"View {len(occluded)} Occluded / Hidden JSON Parts (Not Visible in CAD Render)"):
        occ_rows = "".join(
            f"<tr><td style='padding:6px 10px; border-bottom:1px solid #E2E8F0;'>{html.escape(o['name'])}</td>"
            f"<td style='padding:6px 10px; border-bottom:1px solid #E2E8F0;'>{o['pixel_value']}</td>"
            f"<td style='padding:6px 10px; border-bottom:1px solid #E2E8F0;'>{html.escape(o['reason'])}</td></tr>"
            for o in occluded
        )
        st.markdown(
            "<table style='width:100%; border-collapse:collapse; background:#FFFFFF;'>"
            "<thead><tr style='background:#13315C; color:#FFFFFF; text-align:left;'>"
            "<th style='padding:8px 10px;'>Part Name</th><th style='padding:8px 10px;'>Stencil Value</th><th style='padding:8px 10px;'>Note</th>"
            f"</tr></thead><tbody>{occ_rows}</tbody></table>",
            unsafe_allow_html=True,
        )

# Download Buttons
st.markdown('<div class="section-heading">6. Export Results</div>', unsafe_allow_html=True)
dl1, dl2, dl3 = st.columns(3)

csv_bytes = build_report_csv(sorted_results)

with dl1:
    st.download_button(
        label="Download Highlighted CAD Image",
        data=encode_png_bytes(cad_highlighted_rgb),
        file_name="highlighted_cad.png",
        mime="image/png",
        use_container_width=True,
    )
with dl2:
    st.download_button(
        label="Download Highlighted Real Image",
        data=encode_png_bytes(real_highlighted_rgb),
        file_name="highlighted_real.png",
        mime="image/png",
        use_container_width=True,
    )
with dl3:
    st.download_button(
        label="Download CSV Inspection Report",
        data=csv_bytes,
        file_name="cadvision_inspection_report.csv",
        mime="text/csv",
        use_container_width=True,
    )
