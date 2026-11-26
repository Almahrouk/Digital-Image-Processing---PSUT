# Digital Image Processing — PSUT

**IS 22761 – Computer Vision (Fall 2026)** · Computer Science Department  
**Princess Sumaya University for Technology (PSUT)**  
**Author:** Dana Mohammed Al-Mahrouk (`20248128`) · **Due Date:** 26/11/2026

This repository contains **Assignment 1: Digital Image Processing Fundamentals**, covering five core image-processing topics implemented in Python using OpenCV, NumPy, and Matplotlib. It includes the original assignment specification, executed Jupyter notebooks, input and generated output images, quantitative CSV/table measurements, the final submission archive, and the written report.

---

## Table of Contents

- [Overview of Sections](#overview-of-sections)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Section 1: Image Quantization & Pixelation](#section-1-image-quantization--pixelation)
- [Section 2: Geometrical Transformation — Forward vs. Inverse Mapping](#section-2-geometrical-transformation--forward-vs-inverse-mapping)
- [Section 3: Spatial Filtering — Hybrid Image Construction](#section-3-spatial-filtering--hybrid-image-construction)
- [Section 4: Edge Detection — Effect of Gaussian Smoothing](#section-4-edge-detection--effect-of-gaussian-smoothing)
- [Section 5: Morphological Operations — Counting Circles](#section-5-morphological-operations--counting-circles)
- [Assignment Deliverables & Root Files](#assignment-deliverables--root-files)
- [Libraries & OpenCV APIs Used](#libraries--opencv-apis-used)
- [Troubleshooting](#troubleshooting)
- [Academic Integrity & License](#academic-integrity--license)

---

## Overview of Sections

| Section | Topic | Notebook(s) | Primary Input(s) | Key Result / Output |
|---|---|---|---|---|
| **1** | Image Quantization & Pixelation | [S1-Image-Quantization/](./20248128_assignment1/S1-Image-Quantization/) (3 notebooks) | `Cats.jpg`, `Girl.jpg`, `PSUT.jpeg` | 8-bit to 1-bit quantization, block pixelation (`128` to `1`), MSE/PSNR curves |
| **2** | Geometrical Transformation (Scaling) | [S2-Geometrical-Transformation.ipynb](./20248128_assignment1/S2-Geometrical-Transformation/S2-Geometrical-Transformation.ipynb) | `Cats.jpg` | Manual forward & inverse mapping (`sx=1.5, sy=2.5`) vs. `cv.warpAffine` |
| **3** | Spatial Filtering & Hybrid Images | [S3-Spatial-Filtering/](./20248128_assignment1/S3-Spatial-Filtering/) (4 notebooks) | `marilyn.bmp`, `einstein.bmp` | Hybrid image construction, pyramid scales, zero vs. mirror padding, role swap |
| **4** | Smoothing & Edge Detection | [S4-Edge-Detection.ipynb](./20248128_assignment1/S4-Edge-Detection/S4-Edge-Detection.ipynb) | `noisy_cameraman.tif` | Sobel & Canny comparison across 6 Gaussian settings (`Approach 1` vs. `Approach 2`), `results_table.csv` |
| **5** | Morphological Operations | [S5-Morphological-Operations.ipynb](./20248128_assignment1/S5-Morphological-Operations/S5-Morphological-Operations.ipynb) | `circles.png` | Circle separation via disk erosion (`r=15`) & 8-connected counting (`14` circles) |

---

## Repository Structure

```text
Digital-Image-Processing---PSUT/
├── Assignment 1.pdf                                 # Original assignment specification
├── 20248128_assignment1.zip                         # Submitted assignment archive
├── README.md                                        # Project documentation
├── circles.png                                      # Root copy of Section 5 input (200x252)
├── einstein.bmp                                     # Root copy of Section 3 input (265x225)
├── marilyn.bmp                                      # Root copy of Section 3 input (265x225)
├── noisy_cameraman.tif                              # Root copy of Section 4 input (512x512)
└── 20248128_assignment1/
    ├── 20248128_assignment1_report.docx             # Editable Word report
    ├── 20248128_assignment1_report.pdf              # Final submitted PDF report
    ├── S1-Image-Quantization/
    │   ├── S1-Image-Quantization-Grayscale-Cats-Using-Bit-depth-reduction.ipynb
    │   ├── S1-Image-Quantization-RBG-Girl-Using-Bit-depth-reduction.ipynb
    │   ├── S1-Image-Quantization-Using-Pixelation.ipynb
    │   ├── Cats.jpg                                 # (1354x903x3)
    │   ├── Girl.jpg                                 # (976x735x3)
    │   ├── PSUT.jpeg                                # (1599x1200x3)
    │   ├── Cats-result-bit-depth/                   # bitdepth_1..8.png & *_userinput.png
    │   ├── Cats-result-Pixelation/                  # pixelate_{1,2,4,5,8,10,15,16,20,32,64}.png
    │   ├── Girl-result-bit-depth/                   # bitdepth_1..8.png & *_userinput.png
    │   └── PSUT-result-bit-depth/                   # bitdepth_1..8.png
    ├── S2-Geometrical-Transformation/
    │   ├── S2-Geometrical-Transformation.ipynb
    │   ├── Cats.jpg                                 # (1354x903x3)
    │   └── Cats-result/                             # fwd_scaled.png, inv_scaled.png, warp_scaled_*.png
    ├── S3-Spatial-Filtering/
    │   ├── 1_S3-Spatial-Filtering.ipynb
    │   ├── 2_S3-Spatial-Filtering_Hybrid_parameters.ipynb
    │   ├── 3_S3-Spatial-Filtering_Hybrid_Padding-Techniques.ipynb
    │   ├── 3_S3-Spatial-Filtering_Hybrid_swapping.ipynb
    │   ├── einstein.bmp                             # (265x225x3)
    │   ├── marilyn.bmp                              # (265x225x3)
    │   └── result-images/                           # hybrid_*.png, hybrid_scales*.png, swap_roles.png
    ├── S4-Edge-Detection/
    │   ├── S4-Edge-Detection.ipynb
    │   ├── noisy_cameraman.tif                      # (512x512)
    │   ├── grid_sobel.png                           # Sobel A1 vs. A2 comparison grid
    │   ├── grid_canny.png                           # Canny A1 vs. A2 comparison grid
    │   └── results_table.csv                        # Quantitative edge pixel & component counts
    └── S5-Morphological-Operations/
        ├── S5-Morphological-Operations.ipynb
        ├── circles.png                              # (200x252x3)
        ├── result-ERODE_R-eq-15-OK/                 # Final run (ERODE_R = 15): 14 circles counted
        └── result-ERODE_R-eq-5-KO/                  # Comparison run (ERODE_R = 5)
```

---

## Quick Start

### 1. Environment Setup

Python 3 with Jupyter and standard scientific/vision libraries is required:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install jupyter notebook numpy matplotlib opencv-python pandas
```

### 2. Running the Notebooks

Launch Jupyter from inside `20248128_assignment1` (or open a notebook directly in VS Code / JupyterLab):

```powershell
cd 20248128_assignment1
jupyter notebook
```

### 3. Execution Notes

- **Working directory:** All notebooks load their inputs (e.g., `Cats.jpg`, `marilyn.bmp`, `noisy_cameraman.tif`, `circles.png`) using relative paths inside their respective `S1`–`S5` folders and write outputs into the current working directory.
- **Organized result subfolders:** In `S1`, `S2`, `S3`, and `S5`, generated images from the executed runs were organized into dedicated result subfolders (`Cats-result-bit-depth/`, `Cats-result/`, `result-images/`, `result-ERODE_R-eq-15-OK/`, etc.). Re-running a notebook writes new output images directly alongside the `.ipynb` file (and `2_S3-Spatial-Filtering_Hybrid_parameters.ipynb` expects `hybrid_1.png` in the same folder).
- **Interactive inputs:** The Section 1 notebooks contain `input()` loops for user-specified bit depths (`1`–`8`, non-numeric input to stop) and space-separated pixelation block sizes.

---

## Section 1: Image Quantization & Pixelation

**Folder:** [`20248128_assignment1/S1-Image-Quantization/`](./20248128_assignment1/S1-Image-Quantization/)

### Notebooks

1. [**`S1-Image-Quantization-Grayscale-Cats-Using-Bit-depth-reduction.ipynb`**](./20248128_assignment1/S1-Image-Quantization/S1-Image-Quantization-Grayscale-Cats-Using-Bit-depth-reduction.ipynb)  
   Loads `Cats.jpg` (`cv.IMREAD_GRAYSCALE`), quantizes from `8`-bit down to `1`-bit, supports interactive bit-depth selection (`*_userinput.png`), computes MSE/PSNR in `float64` (preventing `uint8` wraparound), and plots PSNR vs. bit depth (`7` to `1`).
2. [**`S1-Image-Quantization-RBG-Girl-Using-Bit-depth-reduction.ipynb`**](./20248128_assignment1/S1-Image-Quantization/S1-Image-Quantization-RBG-Girl-Using-Bit-depth-reduction.ipynb)  
   Applies element-wise bit-depth quantization across all 3 BGR channels of `Girl.jpg` (converting BGR → RGB for Matplotlib display), includes an interactive user-input loop, and logs per-bit-depth MSE/PSNR. (Additional bit-depth results for `PSUT.jpeg` are saved in `PSUT-result-bit-depth/`.)
3. [**`S1-Image-Quantization-Using-Pixelation.ipynb`**](./20248128_assignment1/S1-Image-Quantization/S1-Image-Quantization-Using-Pixelation.ipynb)  
   Demonstrates spatial quantization (pixelation) on color `Cats.jpg` across block sizes `[128, 64, 32, 16, 8, 4, 2, 1]` and interactive user block sizes (`20, 15, 10, 5`), using `cv.INTER_AREA` downsampling followed by `cv.INTER_NEAREST` upsampling, plus MSE/PSNR evaluation.

### Quantization Formula

For bit depth $n \in \{1, \dots, 8\}$:
- Number of levels: $L = 2^n$, bin width: $\text{step} = 256 / L$
- Bin index: $q = \lfloor \text{pixel} / \text{step} \rfloor$
- Rescaled `uint8` output: $\text{out} = q \cdot \frac{255}{L - 1}$

### Quantitative Results

| Bit Depth | Levels | Grayscale `Cats.jpg` MSE | Grayscale `Cats.jpg` PSNR (dB) | RGB `Girl.jpg` MSE | RGB `Girl.jpg` PSNR (dB) |
|---:|---:|---:|---:|---:|---:|
| 8 | 256 | 0.00 | $\infty$ | 0.00 | $\infty$ |
| 7 | 128 | 0.50 | 51.13 | 0.50 | 51.17 |
| 6 | 64 | 2.78 | 43.70 | 2.29 | 44.53 |
| 5 | 32 | 11.63 | 37.47 | 9.29 | 38.45 |
| 4 | 16 | 45.11 | 31.59 | 38.62 | 32.26 |
| 3 | 8 | 200.52 | 25.11 | 181.53 | 25.54 |
| 2 | 4 | 1048.56 | 17.92 | 946.21 | 18.37 |
| 1 | 2 | 4392.80 | 11.70 | 6712.90 | 9.86 |

**Pixelation (`Cats.jpg`, MSE / PSNR):** `block 64`: `1314.91 / 16.94 dB`, `block 32`: `755.14 / 19.35 dB`, `block 16`: `419.15 / 21.91 dB`, `block 8`: `224.03 / 24.63 dB`, `block 4`: `114.90 / 27.53 dB`, `block 2`: `49.79 / 31.16 dB`, `block 1`: `0.00 / inf`.

**Key findings:**
- PSNR drops by roughly **6–7 dB per bit removed** (halving levels doubles quantization step, quadrupling MSE).
- **8 to 5 bits** remain visually indistinguishable from the original; faint banding starts at **4 bits** (`31.59 dB`), and false contours become clearly visible at **3 bits** (`25.11 dB`).
- Low bit depths produce a **posterized / cartoon-like** effect because smooth gradients collapse into flat constant-tone regions separated by sharp contour boundaries.

---

## Section 2: Geometrical Transformation — Forward vs. Inverse Mapping

**Folder:** [`20248128_assignment1/S2-Geometrical-Transformation/`](./20248128_assignment1/S2-Geometrical-Transformation/)  
**Notebook:** [`S2-Geometrical-Transformation.ipynb`](./20248128_assignment1/S2-Geometrical-Transformation/S2-Geometrical-Transformation.ipynb)

Scales `Cats.jpg` (`1354 × 903 × 3`) non-uniformly by **`sx = 1.5`**, **`sy = 2.5`** to output dimensions **`3385 × 1354 × 3`** without using `cv.resize`:

- **Manual Forward Mapping (`fwd_scaled.png`):** Vectorized with `np.mgrid`; maps each source pixel $(x, y) \mapsto (\text{round}(1.5x), \text{round}(2.5y))$.
- **Manual Inverse Mapping (`inv_scaled.png`):** Vectorized with `np.mgrid`; maps each destination pixel $(x', y') \mapsto (\text{round}(x'/1.5), \text{round}(y'/2.5))$ using nearest-neighbor lookup.
- **OpenCV Affine Baseline (`cv.warpAffine`):** Uses $M = \begin{bmatrix} 1.5 & 0 & 0 \\ 0 & 2.5 & 0 \end{bmatrix}$ with `INTER_NEAREST` (`warp_scaled_nearest.png`), `INTER_LINEAR` (`warp_scaled_linear.png`), and default flags (`warp_scaled_default.png`, which uses `INTER_LINEAR` and inverse mapping).

### Comparison Results

| Comparison | MSE | PSNR (dB) | Differing Pixels |
|---|---:|---:|---:|
| Forward mapping vs. `warpAffine (INTER_NEAREST)` | 7447.23 | 9.41 | 3,358,659 (73.28%) |
| Inverse mapping vs. `warpAffine (INTER_NEAREST)` | 0.74 | 49.45 | 1,354 (0.03%) |
| Inverse mapping vs. `warpAffine (INTER_LINEAR)` | 12.03 | 37.33 | 2,954,411 (64.46%) |

**Key findings:**
- Because $s_x \cdot s_y = 3.75$, forward mapping leaves ~73% of destination pixels unvisited (black dotted holes), whereas inverse mapping visits every destination pixel exactly once without holes or collisions.
- Manual inverse mapping matches `cv.warpAffine(..., INTER_NEAREST)` almost identically (differing only along a single border row of `1,354` pixels).
- Scaling factors $< 1$ prevent holes in forward mapping but cause many-to-one pixel collisions and aliasing.

---

## Section 3: Spatial Filtering — Hybrid Image Construction

**Folder:** [`20248128_assignment1/S3-Spatial-Filtering/`](./20248128_assignment1/S3-Spatial-Filtering/)

Constructs grayscale hybrid images from aligned portraits [`marilyn.bmp`](./20248128_assignment1/S3-Spatial-Filtering/marilyn.bmp) and [`einstein.bmp`](./20248128_assignment1/S3-Spatial-Filtering/einstein.bmp) (`265 × 225`):

$$\text{hybrid} = \text{clip}\!\Big(G_{\sigma_{\text{low}}} * A \;+\; k \cdot \big(B - G_{\sigma_{\text{high}}} * B\big),\; 0,\; 255\Big)$$

with kernel size $k_{\text{size}} = 2 \lceil 3\sigma \rceil + 1$.

### Notebooks

| Notebook | Focus | Key Outputs (`result-images/`) |
|---|---|---|
| [`1_S3-Spatial-Filtering.ipynb`](./20248128_assignment1/S3-Spatial-Filtering/1_S3-Spatial-Filtering.ipynb) | Gaussian LPF, unsharp masking HPF, Laplacian sharpening (`k=1.0`), hybrid construction (`hybrid_1`, `hybrid_2`), and shared-$\sigma$ sweep (`1.5` to `7`) | `hybrid_1.png`, `hybrid_2.png` |
| [`2_S3-Spatial-Filtering_Hybrid_parameters.ipynb`](./20248128_assignment1/S3-Spatial-Filtering/2_S3-Spatial-Filtering_Hybrid_parameters.ipynb) | 6-level Gaussian pyramid (`cv.pyrDown`) at true proportional sizes and upscaled sizes to simulate increasing viewing distance | `hybrid_scales_true_size.png`, `hybrid_scales.png` |
| [`3_S3-Spatial-Filtering_Hybrid_Padding-Techniques.ipynb`](./20248128_assignment1/S3-Spatial-Filtering/3_S3-Spatial-Filtering_Hybrid_Padding-Techniques.ipynb) | Explicit `PAD = 18` border study comparing `cv.BORDER_CONSTANT` (zero) vs. `cv.BORDER_REFLECT_101` (mirror) on LPF, HPF, border intensity profile, and MAE | `hybrid_zero_padding.png`, `hybrid_mirror_padding.png` |
| [`3_S3-Spatial-Filtering_Hybrid_swapping.ipynb`](./20248128_assignment1/S3-Spatial-Filtering/3_S3-Spatial-Filtering_Hybrid_swapping.ipynb) | Compares Marilyn-low/Einstein-high (`A`) against Einstein-low/Marilyn-high (`B`, `C`) at near and `1/8` far views with correlation scores | `hybrid_A.png`, `hybrid_B.png`, `hybrid_C.png`, `swap_roles.png` |

### Key Measurements & Takeaways

- **Padding comparison (`SIGMA_LOW = 3.5`, `SIGMA_HIGH = 1.5`, `PAD = 18`, `marilyn.bmp` LPF):**
  - **Zero padding:** Border MAE = `21.28`, Interior MAE = `11.93`, Border mean = `171.92` (reference `187.90`) — introduces dark vignetting in LPF and a bright halo frame in HPF/hybrid images.
  - **Mirror (`BORDER_REFLECT_101`) padding:** Border MAE = `7.45`, Interior MAE = `11.93`, Border mean = `187.72` — preserves border brightness without false edge artifacts.
- **Role swapping (`AMOUNT = 1.5`, `BORDER_REFLECT`):**
  - **Config A** (Marilyn low `σ=3.5`, Einstein high `σ=1.5`): Far score `0.927`, Near score `0.963` — **best visual hybrid** because Einstein has stronger fine edges/wrinkles while Marilyn has recognizable coarse structure.
  - **Config B / C** (Einstein low `σ=3.5`/`3.0`, Marilyn high `σ=1.5`): Far score `0.981`/`0.978`, Near score `0.925`/`0.921`.
- **Color image filtering:** Filtering the **luminance channel only** (in YCrCb, Lab, or HSV) is recommended over per-channel BGR unsharp masking to avoid color fringing and hue shifts.

---

## Section 4: Edge Detection — Effect of Gaussian Smoothing

**Folder:** [`20248128_assignment1/S4-Edge-Detection/`](./20248128_assignment1/S4-Edge-Detection/)  
**Notebook:** [`S4-Edge-Detection.ipynb`](./20248128_assignment1/S4-Edge-Detection/S4-Edge-Detection.ipynb)

Evaluates **Sobel** (`3×3` gradient magnitude, keeping strongest `10%` of pixels) and **Canny** (`low = 50`, `high = 150`, `L2gradient=True`; smoothed Approach 2 map thresholded at `80`) on [`noisy_cameraman.tif`](./20248128_assignment1/S4-Edge-Detection/noisy_cameraman.tif) (`512 × 512`) using `BORDER_REFLECT`:

- **Baseline:** No Gaussian smoothing.
- **Approach 1 (`A1`):** Smooth original image → Detect edges → Threshold.
- **Approach 2 (`A2`):** Detect edges on noisy image → Smooth edge map → Threshold.

### Quantitative Results ([`results_table.csv`](./20248128_assignment1/S4-Edge-Detection/results_table.csv))

| Kernel | $\sigma$ | Sobel A1 (px / comp) | Sobel A2 (px / comp) | Canny A1 (px / comp) | Canny A2 (px / comp) |
|---|---:|---:|---:|---:|---:|
| *Baseline* | — | 26,219 / 5,439 | — | 90,520 / 3,801 | — |
| `5×5` | 0.8 | 26,215 / 1,566 | 26,215 / 1,211 | 26,277 / 314 | 149,379 / 343 |
| `5×5` | 1.5 | 26,215 / 338 | 26,215 / 325 | 7,887 / 78 | 172,677 / 93 |
| `7×7` | 1.0 | 26,215 / 812 | 26,215 / 685 | 13,458 / 164 | 163,937 / 137 |
| `7×7` | 2.0 | 26,215 / 109 | 26,215 / 104 | **6,256 / 50** | 182,602 / 61 |
| `11×11` | 1.5 | 26,215 / 210 | 26,215 / 193 | 7,064 / 52 | 178,570 / 64 |
| `11×11` | 3.0 | 26,215 / 58 | 26,215 / 32 | 3,525 / 23 | 195,183 / 32 |

### Visual Grids & Findings

- [`grid_sobel.png`](./20248128_assignment1/S4-Edge-Detection/grid_sobel.png) | [`grid_canny.png`](./20248128_assignment1/S4-Edge-Detection/grid_canny.png)
- **Smoothing before detection (`A1`) is clearly superior:** gradients amplify high-frequency noise, so post-detection smoothing (`A2`) blurs noise specks into wide blobs/halos (`57–75%` white pixels in Canny `A2`).
- **Best configuration:** **Canny + Approach 1** with **`7×7`, $\sigma = 2.0$**, yielding clean, 1-pixel-thin, connected contours (`50` components, `6,256` edge pixels) while preserving localization better than `11×11, σ = 3.0`.

---

## Section 5: Morphological Operations — Counting Circles

**Folder:** [`20248128_assignment1/S5-Morphological-Operations/`](./20248128_assignment1/S5-Morphological-Operations/)  
**Notebook:** [`S5-Morphological-Operations.ipynb`](./20248128_assignment1/S5-Morphological-Operations/S5-Morphological-Operations.ipynb)

Separates and counts touching circles in [`circles.png`](./20248128_assignment1/S5-Morphological-Operations/circles.png) (`200 × 252`) via the following pipeline:

1. **Otsu binarization** (`cv2.THRESH_BINARY + cv2.THRESH_OTSU`, black background verified along image borders).
2. **Noise removal:** Morphological opening with a `3×3` disk (`r = 1`).
3. **Hole filling:** Corner flood-fill (`cv2.floodFill` from `(0, 0)`) inverted and OR-combined with the mask.
4. **Separation via disk erosion (`r = 15`):** Chosen from an erosion radius sweep (`r = 0..15`) where component count reaches a stable plateau at **14 circles** (`r = 14, 15`).
5. **Connected-component analysis:** `cv2.connectedComponentsWithStats` with **8-connectivity** and area threshold `MIN_AREA = 30` px.
6. **Annotation & area recovery:** Bounding boxes expanded by `ERODE_R = 15` on each side (`counted_circles.png`) and centroid labels (`circles_counted.png`), plus original area estimation via $\pi(\sqrt{A/\pi} + r)^2$.

### Erosion Sweep & Results

| Erosion Radius `r` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Components** | 1 | 1 | 1 | 1 | 1 | 3 | 3 | 3 | 4 | 5 | 10 | 12 | 13 | 13 | **14** | **14** |

- **Final count (`result-ERODE_R-eq-15-OK/`):** **`14` circles** detected, **`0` components rejected** (`MIN_AREA = 30`).
- **Eroded component areas:** smallest = **`116 px`** (circle #9), largest = **`175 px`** (circle #8).
- **Estimated original circle areas:** **`1,396 px`** (smallest) to **`1,585 px`** (largest), corresponding to circle radii of ~21–22 px.
- **Large disk vs. repeated `3×3` erosion:** On `circles_binary.png`, a single true disk preserves roundness and separates all `14` circles by `r = 14`, whereas repeated `3×3` erosions require `16` iterations and produce angular/diamond-shaped cores.
- **Comparison folder:** [`result-ERODE_R-eq-5-KO/`](./20248128_assignment1/S5-Morphological-Operations/result-ERODE_R-eq-5-KO/) preserves an earlier run with `ERODE_R = 5` for reference alongside the final [`result-ERODE_R-eq-15-OK/`](./20248128_assignment1/S5-Morphological-Operations/result-ERODE_R-eq-15-OK/) outputs.

---

## Assignment Deliverables & Root Files

| File | Description |
|---|---|
| [`Assignment 1.pdf`](./Assignment%201.pdf) | Official PSUT IS 22761 Assignment 1 prompt and questions |
| [`20248128_assignment1_report.pdf`](./20248128_assignment1/20248128_assignment1_report.pdf) | Final submitted PDF report (14 pages) with figures, tables, and answers |
| [`20248128_assignment1_report.docx`](./20248128_assignment1/20248128_assignment1_report.docx) | Editable Microsoft Word source of the report |
| [`20248128_assignment1.zip`](./20248128_assignment1.zip) | Packaged submission ZIP archive |
| [`circles.png`](./circles.png), [`einstein.bmp`](./einstein.bmp), [`marilyn.bmp`](./marilyn.bmp), [`noisy_cameraman.tif`](./noisy_cameraman.tif) | Root-level copies of the assignment dataset images (duplicated inside the relevant section folders so each section runs standalone) |

---

## Libraries & OpenCV APIs Used

- **OpenCV (`cv2`):** `imread`, `imwrite`, `cvtColor`, `resize`, `warpAffine`, `GaussianBlur`, `Laplacian`, `pyrDown`, `copyMakeBorder`, `Sobel`, `magnitude`, `Canny`, `threshold`, `getStructuringElement`, `morphologyEx`, `erode`, `floodFill`, `connectedComponentsWithStats`, `rectangle`, `circle`, `putText`
- **NumPy (`numpy`):** Vectorized `np.mgrid` coordinate mapping, `float32`/`float64` precision casting, clipping, percentile thresholding, MSE/PSNR metrics
- **Matplotlib (`matplotlib`):** Multi-panel comparison grids, grayscale colormaps (`vmin=0, vmax=255`), intensity profiles, area histograms, high-DPI figure export
- **pandas / csv:** Structured parameter sweeps and CSV export (`results_table.csv`)

---

## Troubleshooting

- **`FileNotFoundError` / image fails to load:** Ensure the Jupyter kernel working directory is the specific section folder (`S1-Image-Quantization/`, `S2-Geometrical-Transformation/`, etc.) containing the input image.
- **Wrong colors in Matplotlib:** OpenCV loads color images in **BGR** order; notebooks call `cv.cvtColor(..., cv.COLOR_BGR2RGB)` before `plt.imshow`.
- **Notebook appears paused:** In Section 1 (`userinput` cells), check for an active `input()` prompt waiting in the notebook UI and enter a non-numeric value to exit the loop.
- **Pre-generated vs. new outputs:** Existing outputs are stored in subfolders (`Cats-result/`, `result-images/`, `result-ERODE_R-eq-15-OK/`), while re-running notebooks writes new image files directly into the notebook's current directory.

---

## Academic Integrity & License

No explicit open-source license file is included in this repository. This codebase and report were created for **IS 22761 – Computer Vision** coursework at **Princess Sumaya University for Technology (PSUT)**. If referencing this work, adhere to your institution's academic integrity and attribution policies.
