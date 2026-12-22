# Sketch2CAD

### Real-Time Engineering Sketch to CAD Conversion Using Computer Vision and Machine Learning

## Project Overview

Sketch2CAD is an engineering software project designed to convert hand-drawn sheet-metal flat patterns into precise, editable, CAD-compatible digital drawings using computer vision, machine learning, and mathematical geometry reconstruction.

The project aims to bridge the gap between traditional engineering sketching and computer-aided design by automating the digitization of physical sketches. Rather than requiring engineers to manually recreate their drawings in CAD software, Sketch2CAD aims to allow users to capture sketches through a camera and reconstruct them into structured geometric representations.

The initial implementation focuses on sheet-metal flat patterns, with a modular architecture designed to support additional engineering domains in the future, including HVAC duct layouts, electrical single-line diagrams, and piping and instrumentation diagrams (P&IDs).

## Getting Started

Requires Python 3.11+ (developed on 3.13) and Git.

```powershell
git clone https://github.com/adn42-ui/Sketch2CAD.git
cd Sketch2CAD
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Generate synthetic flat patterns (PNG + DXF + ground-truth JSON per sample):

```powershell
python -m sketch2cad.synthetic --n 100 --out data/synthetic/clean --seed 0
```

Add `--shapes varied` for L/T/U outlines, notches, tabs, chamfered/filleted corners and rectangular cutouts (default `classic` is rectangles only):

```powershell
python -m sketch2cad.synthetic --shapes varied --n 100 --out data/synthetic/varied --seed 0
```

Turn them into hand-drawn sketches and simulated phone photos (labels stay aligned):

```powershell
python -m sketch2cad.augment --src data/synthetic/clean --out data/synthetic/sketch --variants 2
```

Score the preprocessing stage (paper detection, flattening, ink extraction) against ground truth:

```powershell
python -m sketch2cad.bench_preprocess --n 200
```

The current baseline is in [docs/preprocess_baseline.txt](docs/preprocess_baseline.txt).

Score feature detection (cut lines, bend lines, holes, slots) end to end from photos:

```powershell
python -m sketch2cad.bench_detect --n 200
```

Baseline: [docs/detect_baseline.txt](docs/detect_baseline.txt).

Convert a photo of a sketch to DXF (give the part's real overall width and height in mm):

```powershell
python -m sketch2cad.convert path\to\photo.jpg --width-mm 200 --height-mm 150
```

Labelling real photos: run `convert` on the photo, open the DXF in any CAD program (LibreCAD, QCAD, Fusion, AutoCAD...) and fix it by hand, keeping the `CUT`, `BEND_UP`, `BEND_DOWN` and `BEND_NOTES` layers. Then import it back as ground truth. The sheet thickness is stored in the DXF header; if your CAD program dropped it, add `--thickness T` (mm):

```powershell
python -m sketch2cad.dxf_import fixed.dxf --out label.json
```

Warnings (unclosed loops, missing bend notes, ignored layers) are printed. Method and limits are in the `dxf_import.py` docstring.

Real photos and ground truth: collect your own sketches and label them with `python -m sketch2cad.real_data add|validate|list|stats`; see [docs/real_data.md](docs/real_data.md). The photos live in `data/real/`, which git ignores.

End-to-end accuracy on simulated photos: `python -m sketch2cad.bench_reconstruct --n 150 --both`, baseline in [docs/reconstruct_baseline.txt](docs/reconstruct_baseline.txt).

See each preprocessing and detection step on your own photo:

```powershell
python -m sketch2cad.demo path\to\photo.jpg
```

The ground-truth format is described in [docs/ground_truth_format.md](docs/ground_truth_format.md).

`requirements.txt` installs the CPU build of PyTorch. For an NVIDIA GPU, install the CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) first.

Run the tests:

```powershell
pytest
```

## Repository Structure

```
Sketch2CAD/
├── data/            Training and testing data (raw/, synthetic/, processed/ — not tracked in git)
├── notebooks/       Exploratory data analysis
├── src/sketch2cad/  Main application code
├── models/          Trained ML models (not tracked in git)
├── tests/           Accuracy and unit tests
├── outputs/         Generated CAD files (not tracked in git)
├── docs/            Technical documentation
├── README.md
├── requirements.txt
└── .gitignore
```

## Problem Statement

Converting hand-drawn engineering sketches into CAD drawings is often a time-consuming manual process. Engineers must recreate geometric features, enter dimensions, establish constraints, and correct inconsistencies introduced during sketching.

Traditional image digitization methods primarily reproduce visual information without understanding the underlying engineering geometry.

Sketch2CAD aims to address this limitation by recognizing geometric primitives, interpreting engineering features, correcting geometric inconsistencies, and generating editable CAD files rather than static images.

## Project Objectives

- Develop a real-time computer vision pipeline for engineering sketch recognition.
- Detect and classify geometric primitives, including lines, circles, arcs, and polygons.
- Distinguish between cut lines, bend lines, holes, and other sheet-metal features.
- Recognize handwritten engineering dimensions and annotations.
- Reconstruct precise geometry using mathematical optimization and geometric constraints.
- Generate synthetic training datasets with automatically labeled geometric features.
- Compare classical computer vision, deep learning, and hybrid reconstruction approaches.
- Export reconstructed drawings into industry-compatible DXF files.
- Establish a scalable architecture for future engineering applications.

## Initial Domain: Sheet-Metal Flat Patterns

The first version of Sketch2CAD will specialize in two-dimensional sheet-metal flat patterns.

Sheet-metal flat patterns represent the unfolded geometry of components before bending and fabrication. Their structured geometric features make them suitable for computer vision, mathematical reconstruction, and automated CAD generation.

The initial system will target the recognition of:

- External boundaries
- Straight cut lines
- Circular holes
- Arcs and curved edges
- Internal cutouts
- Bend lines
- Geometric relationships
- Handwritten dimensions
- Bend annotations

## System Architecture

The proposed system consists of seven primary stages:

1. **Image Acquisition** — Capture engineering sketches using uploaded images or a live camera feed.
2. **Image Preprocessing** — Improve image quality through grayscale conversion, noise reduction, adaptive thresholding, perspective correction, and edge detection.
3. **Geometric Feature Recognition** — Identify geometric primitives and engineering-specific features using classical computer vision and trained machine learning models.
4. **Engineering Annotation Recognition** — Extract handwritten dimensions, measurement units, and engineering annotations using optical character recognition.
5. **Geometric Reconstruction** — Transform detected features into mathematical representations. Apply geometric constraints and numerical optimization to correct inconsistencies, connect endpoints, and reconstruct accurate shapes.
6. **CAD Generation** — Convert reconstructed geometry into structured vector representations and export editable DXF files.
7. **Real-Time Visualization** — Display reconstructed geometry alongside the original camera input, allowing users to review and validate detected features before exporting the final drawing.

## Data Collection and Synthetic Data Generation

Sketch2CAD will investigate publicly available engineering and CAD datasets, including:

- [SketchGraphs](https://github.com/PrincetonLIPS/SketchGraphs)
- [DraftForge](https://huggingface.co/datasets/dattasid/draftforge-cad-engineering-drawings)
- [SketchEPM](https://di-huang.github.io/THU-CAD-Freehand-Sketch-Dataset/index.html)
- Publicly available sheet-metal engineering drawings

Dataset suitability, licensing, and domain coverage are tracked in [docs/data_sources.md](docs/data_sources.md).

To address the limited availability of paired hand-drawn sketches and corresponding CAD files, the project will also develop a synthetic data generation pipeline.

Precise geometric drawings will be generated programmatically and transformed into simulated hand-drawn sketches using controlled distortions, including:

- Irregular and shaky lines
- Variable stroke thickness
- Incomplete geometric features
- Perspective distortion
- Image rotation
- Lighting variations
- Background noise
- Camera blur

Each synthetic sample will contain an input image, a ground-truth geometric representation, and a corresponding CAD file.

This approach will enable automated annotation, controlled experimentation, and quantitative evaluation of reconstruction accuracy.

## Machine Learning and Research Methodology

The project will investigate and compare three approaches to engineering sketch reconstruction.

- **Classical Computer Vision** — A baseline system using edge detection, Hough transforms, contour analysis, corner detection, and geometric curve fitting.
- **Deep Learning** — A learned recognition system trained on synthetic and real-world engineering sketches to identify geometric primitives and engineering-specific features.
- **Hybrid Reconstruction** — A combined approach integrating machine learning predictions with mathematical optimization and geometric constraints to improve reconstruction accuracy and consistency.

The objective is to evaluate whether hybrid methods can outperform standalone computer vision and deep learning approaches in engineering sketch reconstruction.

## Mathematical Foundations

Sketch2CAD will incorporate concepts from applied mathematics, including linear algebra, analytic geometry, coordinate transformations, projective geometry, least-squares estimation, numerical optimization, geometric constraint solving, curve fitting, and probability and statistics.

These mathematical techniques will support the conversion of imperfect visual observations into structured geometric representations.

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core development language |
| OpenCV | Computer vision and real-time image processing |
| NumPy | Numerical computation and linear algebra |
| SciPy | Optimization and geometric fitting |
| PyTorch | Deep learning and model training |
| Pandas | Dataset management and evaluation |
| Matplotlib | Data visualization |
| Pillow | Image manipulation and augmentation |
| ezdxf | CAD file generation and DXF export |
| Jupyter Notebook | Exploratory analysis and experimentation |
| PySide6 | Planned graphical user interface |
| Git and GitHub | Version control and documentation |

## Performance Evaluation

The system will be evaluated using quantitative metrics, including:

- Geometric primitive detection precision, recall, and F1-score
- Dimensional reconstruction error
- Endpoint positioning error
- Circle center and radius estimation error
- Geometric constraint satisfaction rate
- CAD reconstruction success rate
- Inference latency
- Frames per second
- Robustness under varying image conditions

Performance will be compared across classical, deep learning, and hybrid approaches using held-out synthetic and real-world sketches.

## Project Roadmap

### Phase 1 — Data Foundation

- [ ] Investigate existing engineering datasets
- [ ] Collect sheet-metal flat pattern examples
- [ ] Develop a synthetic data generation pipeline
- [ ] Establish ground-truth annotation formats

### Phase 2 — Computer Vision

- [ ] Implement image preprocessing
- [ ] Develop line and circle detection
- [ ] Implement arc and contour recognition
- [ ] Distinguish cut lines from bend lines
- [ ] Establish baseline performance metrics

### Phase 3 — Machine Learning

- [ ] Prepare training and validation datasets
- [ ] Train geometric feature recognition models
- [ ] Evaluate model performance
- [ ] Compare machine learning with classical computer vision

### Phase 4 — CAD Reconstruction

- [ ] Implement geometric constraint solving
- [ ] Develop dimensional calibration
- [ ] Integrate handwritten dimension recognition
- [ ] Generate editable DXF files
- [ ] Validate reconstructed geometry

### Phase 5 — Real-Time Application

- [ ] Integrate live camera input
- [ ] Implement real-time inference
- [ ] Develop a graphical user interface
- [ ] Add interactive drawing validation
- [ ] Optimize processing speed
- [ ] Release a functional prototype

## Future Development

Potential extensions beyond the initial implementation include HVAC duct layout recognition, electrical single-line diagram digitization, piping and instrumentation diagram reconstruction, three-dimensional sheet-metal reconstruction, automated bend and fold simulation, parametric CAD generation, integration with existing CAD platforms, and mobile-based engineering sketch capture.

## Project Limitations

Sketch2CAD is an experimental engineering software project. Reconstructed drawings will require human validation before being used for manufacturing or other engineering applications.

Accurate physical dimensions require reliable calibration or explicitly provided measurements. The system is not intended to replace professional engineering judgment or manufacturing quality-control procedures.

Measured performance, what each number means, and known weaknesses are listed in [CURRENT_LIMITATIONS.md](CURRENT_LIMITATIONS.md).

## Project Status

**Currently in development.** A working photo-to-DXF prototype exists for synthetic drawings: general outlines (L, T, U, notches, tabs, chamfers, fillets, cutouts), holes, slots and bend lines. Reading handwritten dimensions and the dimension-driven constraint solver are being built, and collection of real sketches is starting. See [CURRENT_LIMITATIONS.md](CURRENT_LIMITATIONS.md) for measured performance; all of it is synthetic except the EMNIST digit test.

## Author

**Akachidike David Nweze**

Data Science | Applied Mathematics

New Jersey Institute of Technology

## Vision

Sketch2CAD aims to make engineering design more accessible and efficient by transforming informal physical sketches into structured digital engineering representations through computer vision, machine learning, and applied mathematics.
