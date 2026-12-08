# CADVision – AI-Powered CAD Part Inspection System

**CADVision** is a lightweight, explainable computer-vision quality inspection application built with **Python, OpenCV, NumPy, Streamlit, Matplotlib, and Pillow**.  
Given a digital CAD render, its segmentation mask, a part-name JSON mapping, and a real-world photograph of a physical assembly, CADVision automatically aligns the images and verifies whether every visible CAD component is **Present**, **Absent (Missing)**, or **Uncertain**.

---

## Project Structure

```text
CADVision/
├── .streamlit/
│   └── config.toml          # Clean white & dark blue Streamlit theme settings
├── app.py                   # Streamlit industrial quality inspection dashboard
├── preprocessing.py         # Image/mask/JSON loading, channel detection, CLAHE & gradients
├── detection.py             # Multi-stage CAD-to-Real alignment & component presence detector
├── visualization.py         # Green/Red/Yellow overlay rendering & non-overlapping labels
├── requirements.txt         # Minimal dependencies for local & Streamlit Cloud deployment
├── README.md                # Setup, usage, methodology, limitations & deployment guide
├── architecture.md          # Problem Statement 2 architecture explanation
├── architecture.png         # Problem Statement 2 high-level architecture diagram
├── outputs/                 # Generated highlighted images, CSV reports & live screenshots
└── sample_data/             # Provided VizExperts dataset (TestCase 1 & TestCase 2)
```

---

## Key Features

- **No Heavy Deep Learning Required:** Uses classical, transparent OpenCV computer vision (no YOLO/TensorFlow/training data required).
- **Handles Synthetic-to-Real Domain Gap:** Aligns teal/pink CAD renders with matte-grey real photographs across different lighting, backgrounds, scales, and slight camera angles.
- **Supports Provided Dataset & Custom Uploads:** Automatically reads VizExperts `0000.json` (`StencilValue` + `Name`) and multi-channel `Mask_00_00.bmp` stencil masks, as well as standard `{part_name: pixel_value}` JSON maps.
- **Anti-Aliasing & Occlusion Filtering:** Automatically filters out 1-pixel mask boundary interpolation artifacts and flags CAD parts that are occluded/hidden from the current camera angle.
- **Honest Failure Handling:** Includes an alignment quality gate—if a real photograph cannot be reliably aligned with the CAD view, components are marked **Uncertain** instead of producing fake detections.
- **Interactive Industrial Dashboard:**
  - Side-by-side CAD vs. Real preview
  - One-click **RUN INSPECTION**
  - Summary KPI cards (Total, Detected, Missing, Uncertain)
  - Color-coded component table (`Part Name | Status | Confidence`)
  - **Green** (Present), **Red** (Missing), and **Yellow** (Uncertain) highlighted CAD and Real images
  - Dedicated Missing Components alert section
  - Download buttons for Highlighted CAD Image, Highlighted Real Image, and CSV Inspection Report

---

## How to Run Locally

### 1. Clone the Repository
```bash
git clone <your-github-repo-url>
cd CADVision
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

In the sidebar, you can either:
- **Select a preloaded sample case** under *Sample Dataset* (TestCase 1 or TestCase 2), or
- **Upload your own** CAD Image, Real Image, Mask Image, and JSON File.

Then click **RUN INSPECTION**.

---

## How the Detection Methodology Works (In Simple Terms)

1. **Mask & JSON Parsing (`preprocessing.py`):**
   - Reads the JSON mapping of `Part Name -> Pixel Value`.
   - Automatically detects which channel of the mask image holds the stencil IDs (for example, the red channel in 24-bit `.bmp` masks).
   - Separates genuinely visible components from occluded parts (0 pixels or 1-pixel anti-aliasing border noise).
2. **CAD-to-Real Alignment (`detection.py`):**
   - Evaluates candidate initial transforms (**Identity**, **Phase Correlation** for shifts, and **SIFT/ORB + RANSAC Homography**).
   - Runs **Coarse-to-Fine Gradient ECC (`cv2.findTransformECC`)** from Affine $\rightarrow$ Homography on CLAHE-normalized Sobel gradient magnitude maps. Because gradient edges match even when CAD colors (teal/pink) differ from real paint (grey), ECC achieves sub-pixel alignment on real photographs.
   - Checks an **Alignment Reliability Gate** (ECC correlation score + homography geometry check). Unreliable alignments report **Uncertain** instead of fake detections.
3. **Component-Wise Visual Verification (`detection.py`):**
   - Warps the CAD image and stencil mask into the real photograph's coordinate frame.
   - Scores each component using four interpretable OpenCV cues:
     - **Edge Recall:** Do the CAD component's edges appear at the aligned location in the real photo?
     - **Gradient Cosine Similarity:** Does the local edge structure match the CAD shape?
     - **Local 3D Relief / Contrast:** Real fasteners cast shadows and specular highlights (`p95 - p5` intensity spread and standard deviation), whereas painted-over flat spots have near-zero relief.
     - **Interior Texture Check:** Distinguishes genuine solid bolts from **empty bolt holes** (which still have an outer circular rim but smooth empty interiors).
   - Combines cues into a `0–100%` confidence score and classifies each component as **Present** ($\ge 62\%$), **Uncertain** ($45\%\text{–}62\%$), or **Absent** ($< 45\%$).

---

## Limitations

- **Single-View 2D Visibility:** Components on the back or inside hidden walls of a 3D CAD assembly cannot be verified from a single 2D photograph; they are reported as occluded/not visible in the current view.
- **Large Out-of-Plane Camera Angle Changes:** Planar homography + ECC handles moderate perspective shifts, scale, and in-plane rotation, but cannot align drastically different 3D viewpoints (e.g., front CAD render vs. side photograph).
- **No Metric Dimensioning Without Calibration:** In 2D pixel space without camera calibration and a physical scale target, exact millimeter dimensions cannot be measured (addressed in [architecture.md](architecture.md) for Problem Statement 2).

---

## Deploying to Streamlit Community Cloud

1. Push the `CADVision/` folder to a public (or private) GitHub repository. Make sure `requirements.txt`, `app.py`, `preprocessing.py`, `detection.py`, `visualization.py`, `.streamlit/config.toml`, and `sample_data/` are included.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, select your repository and branch, and set **Main file path** to `app.py` (or `CADVision/app.py` if `CADVision/` is a subfolder).
4. Click **Deploy** — Streamlit Cloud will automatically install `requirements.txt` (`opencv-python-headless` requires no system GUI libraries) and launch the live URL.

---

## Problem Statement 2 (Position, Dimension & Orientation Inspection)

See [architecture.md](architecture.md) and [architecture.png](architecture.png) for the full 8-stage system architecture, camera calibration requirements, and 3D depth-sensor upgrade design.
