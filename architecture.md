# Problem Statement 2: High-Level Architecture for Position, Dimension & Orientation Inspection

![CADVision Problem Statement 2 Architecture](architecture.png)

## Overview

In **Problem Statement 1**, CADVision determines whether each visible CAD component is **Present**, **Absent**, or **Uncertain** in a 2D photograph.  
In **Problem Statement 2**, the system is extended into a full **metrology & assembly verification architecture** capable of detecting four defect classes:

1. **Missing Components** — Parts present in the CAD BOM/render that do not exist in the real assembly.
2. **Incorrect Component Position** — Parts present on the assembly but shifted ($\Delta x, \Delta y$) from their nominal CAD coordinates.
3. **Incorrect Component Dimensions** — Parts whose physical width, height, diameter, or area violates CAD tolerances ($\Delta W, \Delta H, \Delta A$).
4. **Incorrect Component Orientation** — Parts rotated ($\Delta \theta$) out of alignment relative to the CAD specification (e.g., an asymmetric bracket mounted upside-down or a slot misaligned).

---

## Stage-by-Stage Pipeline & Technologies

### 1. Input Images
- **Inputs:** Digital CAD Reference Image (`*_CAD.png`), CAD Segmentation Mask (`*_Mask.bmp` / `.png`), Part Mapping JSON (`*_PartNamesToPixelMap.json`), Real Inspection Photograph (`*_Real.jpeg` / `.png`), and optional Camera Calibration File (`camera_intrinsics.json`).
- **Technologies:** Pillow, OpenCV (`cv2.imread`), Python `json`.

### 2. Image Preprocessing
- **Purpose:** Normalize lighting differences between synthetic CAD renders and shop-floor photographs, suppress sensor noise, and extract stable edge representations.
- **Operations:**
  - Grayscale conversion & **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to handle uneven illumination and metallic glare.
  - Bilateral / Gaussian denoising to suppress surface grain without blurring part boundaries.
  - **Sobel Gradient Magnitude** and **Canny Edge Detection** for illumination-invariant structural cues.
- **Technologies:** OpenCV (`cv2.createCLAHE`, `cv2.Sobel`, `cv2.Canny`, `cv2.GaussianBlur`), NumPy.

### 3. Camera Calibration & Image Alignment
- **Purpose:** Remove lens distortion and warp the CAD model & mask precisely onto the real camera viewpoint.
- **Operations:**
  - **Intrinsic Calibration & Undistortion:** Apply camera matrix $K$ and distortion coefficients $(k_1, k_2, p_1, p_2)$ using `cv2.undistort()` so straight edges remain straight across the frame.
  - **Coarse-to-Fine Registration:** Combine **SIFT/ORB + RANSAC Homography** (or fiducial marker PnP) with **Gradient-based ECC (`cv2.findTransformECC`)** from Affine $\rightarrow$ Homography to achieve sub-pixel CAD-to-Real alignment.
  - **Alignment Quality Gate:** Reject unreliable warps (low ECC correlation or degenerate homography) and report `Uncertain` instead of false measurements.
- **Technologies:** OpenCV (`cv2.calibrateCamera`, `cv2.undistort`, `cv2.findHomography`, `cv2.findTransformECC`), NumPy.

### 4. Component Detection & Segmentation
- **Purpose:** Isolate both the **expected CAD region** and the **actual physical part contour** in the real photograph.
- **Operations:**
  - Warp the CAD stencil mask into Real image coordinates using the verified Homography $H$ to obtain each component's nominal ROI.
  - Inside and slightly around each nominal ROI (expanded search window to catch shifted parts), segment the real physical component using adaptive thresholding, GrabCut / watershed seeded by the warped mask, or Canny contour extraction (`cv2.findContours`).
  - Filter out 1-pixel anti-aliasing mask artifacts using connected-component analysis (`cv2.connectedComponentsWithStats`).
- **Technologies:** OpenCV (`cv2.warpPerspective`, `cv2.findContours`, `cv2.connectedComponentsWithStats`, `cv2.grabCut`).

### 5. Feature Extraction
- **Purpose:** Extract geometric, structural, and appearance descriptors for both the expected CAD component and the segmented real component.
- **Extracted Features:**
  - **Presence cues:** Boundary edge recall, gradient magnitude cosine similarity, local 3D contrast relief, and interior texture density.
  - **Position cues:** Component centroid $(c_x, c_y)$ via image moments (`cv2.moments`).
  - **Dimension cues:** Minimum-area rotated bounding box (`cv2.minAreaRect` $\rightarrow$ width $w$, height $h$), equivalent diameter, perimeter, and contour area.
  - **Orientation cues:** Principal axis angle $\theta$ from PCA / image central moments, **Hu Moments** (`cv2.HuMoments`), and local ORB/SIFT keypoint orientation histograms for asymmetric parts.
- **Technologies:** OpenCV (`cv2.moments`, `cv2.minAreaRect`, `cv2.HuMoments`), NumPy (`np.linalg.svd` / PCA).

### 6. CAD vs Real Comparison
- **Purpose:** Match each segmented real part to its CAD counterpart and verify presence before running geometric tolerance checks.
- **Operations:**
  - Compute the multi-cue **Presence Confidence Score** ($0\text{–}100\%$) to classify each component as **Present**, **Absent** (missing), or **Uncertain**.
  - Compare shape similarity (IoU of aligned masks and Hu Moment distance) to confirm the detected contour actually matches the expected part geometry.
- **Technologies:** NumPy, OpenCV (`cv2.matchShapes`).

### 7. Position, Dimension & Orientation Validation
- **Purpose:** Validate spatial placement, physical size, and angular alignment against engineering tolerances.
- **Checks Performed (for Present components):**
  1. **Position Error ($\Delta d$):** Euclidean distance between real centroid $(c_x^{\text{real}}, c_y^{\text{real}})$ and expected CAD centroid $(c_x^{\text{cad}}, c_y^{\text{cad}})$, converted to millimeters:
     $$\Delta d_{\text{mm}} = \text{scale}_{\text{mm/px}} \cdot \sqrt{(c_x^{\text{real}} - c_x^{\text{cad}})^2 + (c_y^{\text{real}} - c_y^{\text{cad}})^2}$$
     Flag **Incorrect Position** if $\Delta d_{\text{mm}} > \tau_{\text{pos}}$.
  2. **Dimension Error ($\Delta W, \Delta H, \Delta A$):** Compare rotated bounding box dimensions $(w_{\text{real}}, h_{\text{real}})$ and area against calibrated CAD dimensions $(w_{\text{cad}}, h_{\text{cad}})$. Flag **Incorrect Dimensions** if $|\Delta W| > \tau_{\text{dim}}$ or $|\Delta H| > \tau_{\text{dim}}$.
  3. **Orientation Error ($\Delta \theta$):** Compare principal axis / local keypoint rotation angle $\theta_{\text{real}}$ vs $\theta_{\text{cad}}$ (accounting for part symmetry, e.g., $60^\circ$ periodicity on hex bolts vs $360^\circ$ on brackets). Flag **Incorrect Orientation** if $|\Delta \theta| > \tau_{\theta}$.
- **Technologies:** NumPy geometric calculations, OpenCV (`cv2.minAreaRect`, `cv2.solvePnP`).

### 8. Final Inspection Report
- **Outputs:**
  - Color-coded visual overlays (**Green** = Pass, **Red** = Missing, **Orange/Blue** = Position/Dimension/Orientation Defect, **Yellow** = Uncertain).
  - Component-wise QA table with Presence Status, Position Offset (mm), Dimension Deviation (mm), Orientation Error ($^\circ$), and Confidence (%).
  - Exportable CSV / PDF inspection log for manufacturing traceability.
- **Technologies:** Streamlit, Pillow, Matplotlib, Python `csv`.

---

## Why Camera Calibration & Known Physical Scale Are Required for Dimension Checking

A standard 2D image only measures distances in **pixels**, not **millimeters**. Without calibration, accurate physical dimension checking is impossible because:

1. **Unknown Pixels-to-Millimeters Scale:** Moving the camera 10 cm closer makes every part look larger in pixels even though its physical size has not changed. A known physical scale reference is required—either from:
   - A **calibrated checkerboard / ArUco / AprilTag target** in the workspace,
   - A **fixed camera-to-conveyor working distance** with calibrated focal length $(f_x, f_y)$, or
   - A **known rigid datum dimension** on the assembly (e.g., CAD plate width in mm).
2. **Lens Distortion:** Wide-angle smartphone and industrial lenses introduce radial barrel/pincushion distortion, bending straight edges and stretching part sizes near image borders. **Camera intrinsic calibration** (`K` matrix + distortion coefficients) corrects this geometric warping.
3. **Perspective Foreshortening:** If the camera is not strictly perpendicular to the inspection plane, parts closer to the camera appear larger than identical parts farther away. **Homography rectification** (mapping the inspection plane to a fronto-parallel metric plane using known CAD landmarks or calibration tags) ensures uniform $\text{mm/px}$ across the surface.

---

## How 3D Cameras or Depth Sensors Improve the System

Replacing or augmenting a single 2D RGB camera with a **3D camera / depth sensor** (such as **RGB-D structured light**, **active stereo vision**, **Time-of-Flight (ToF)**, or a **laser line profiler**) solves the core limitations of 2D inspection:

1. **True Millimeter Scale Independent of Camera Distance:** Each pixel has an explicit 3D coordinate $(X, Y, Z)$ in millimeters, enabling direct metric measurement of width, height, hole diameter, and Z-depth without fragile 2D scale assumptions.
2. **Reliable Detection of Low-Contrast & Same-Color Parts:** In the VizExperts dataset, both the metal box and bolts are matte grey. A 2D RGB camera struggles when a grey bolt sits on a grey plate, whereas a **depth map clearly separates a protruding bolt head ($+8\text{ mm}$ height) from an empty recessed hole ($-5\text{ mm}$ depth)**.
3. **6-DoF Pose & Full 3D Alignment (ICP):** Instead of 2D image homography (which only works accurately for planar surfaces), 3D point clouds from a depth sensor can be aligned directly against the **3D CAD mesh (STEP/STL)** using **Iterative Closest Point (ICP)** or **FPFH + RANSAC**, handling arbitrary camera angles and complex 3D geometries.
4. **Z-Axis Defect Detection:** Detects assembly errors invisible in 2D—such as a bolt that is present in $(X, Y)$ but **partially unscrewed / not seated flush** ($Z$-height error), warped sheet metal, or missing sunken washers.
5. **Illumination & Shadow Invariance:** Active depth sensors (structured light / laser triangulation) are largely unaffected by ambient factory lighting changes, shadows, or painted surface color variations.
