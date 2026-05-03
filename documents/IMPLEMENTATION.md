# Implementation Details

**Author: Chong Kiat Lim**

---

## Overview

This project implements an end-to-end AI workflow for mining road and traffic scenarios from crowdsourced dashcam imagery (Mapillary), and generating optimal driving routes to cover all discovered scenario locations.

![Workflow Overview](images/example_gui.jpg)

---

## Architecture

The system consists of three main components, each implemented as a standalone Streamlit/Gradio application and orchestrated together in a unified workflow app:

### 1. Camera Data Extraction (`src/MapillaryDownloaderApp.py`)

- **Purpose:** Download geotagged drive camera images from Mapillary's public API.
- **API:** Mapillary Graph API v4 (`graph.mapillary.com`)
- **Authentication:** OAuth token stored in `.env` file (`MLY_ACCESS_TOKEN`)
- **Features:**
  - Interactive bounding box selection via Folium map
  - Configurable drive age filter (days)
  - Multi-threaded image download with retry strategies
  - EXIF metadata writing (GPS, camera info, timestamps) via `pyexiv2`
  - Download frequency throttling to manage API rate limits
  - Sequence-based organization of downloaded images

### 2. GenAI Image Mining (`generative-ai-image-search-application/`)

- **Purpose:** Use natural language prompts to search/filter images for specific scenarios.
- **Model:** OpenAI CLIP (Contrastive Language-Image Pre-Training) foundation model
- **Default variant:** `openai/clip-vit-base-patch32` (configurable via `CLIP_MODEL_NAME` env var)
- **Features:**
  - Zero-shot image classification using natural language
  - Probability-based ranking and threshold filtering
  - GPU acceleration (CUDA) when available, CPU fallback
  - Batch processing of image collections
  - CSV export of mining results with probabilities

### 3. Optimal Route Generation (`src/GenerateOptimalRouteApp.py`)

- **Purpose:** Generate an optimized driving route to cover all mined scenario locations.
- **Routing Engine:** Open Source Routing Machine (OSRM) via public API
- **Features:**
  - EXIF GPS extraction from geotagged images
  - Travelling Salesman Problem (TSP) optimization via OSRM trip endpoint
  - Interactive Folium map with image popups at each location
  - Google Maps URL generation for navigation
  - Export as GeoJSON, CSV, HTML, and ZIP archive

### 4. Unified Workflow (`src/WorkflowApp.py`)

- **Purpose:** Orchestrate all three steps in a single Streamlit application with tab-based navigation.
- **Features:**
  - Step-by-step guided workflow with progress indicator
  - Session state management across steps
  - Support for both fresh downloads and existing image folders
  - Combined export of all results

---

## Data Flow

```
Mapillary API  →  Downloaded Images (EXIF-tagged)
                        ↓
              CLIP Model Inference
                        ↓
              Filtered Images (matched scenarios)
                        ↓
              OSRM Route Optimization
                        ↓
              Map + GeoJSON + Google Maps URL + Export ZIP
```

---

## Key Design Decisions

1. **Modular Architecture:** Each step works independently or as part of the orchestrated workflow.
2. **EXIF-based Geolocation:** All spatial data is embedded directly in image EXIF metadata, enabling portability.
3. **Zero-shot Classification:** CLIP eliminates the need for training data or fine-tuning for new scenario types.
4. **Public APIs:** OSRM and Mapillary are both open/free, making the system reproducible without proprietary services.
5. **Session State:** Streamlit session state preserves intermediate results between workflow steps.

---

## Project Structure

```
├── src/
│   ├── WorkflowApp.py              # Unified 3-step workflow
│   ├── MapillaryDownloaderApp.py    # Step 1: Image download
│   ├── GenerateOptimalRouteApp.py   # Step 3: Route generation
│   ├── metadata_writer.py          # EXIF metadata writing utility
│   ├── model.py                    # PictureType enum
│   └── generate_map_route.ipynb    # Notebook version of route generation
├── generative-ai-image-search-application/  # Step 2: CLIP mining (submodule)
├── mapillary-python-sdk/           # Mapillary SDK (submodule)
├── tests/                          # Pytest unit tests
├── documents/                      # Documentation
├── .env                            # API tokens (git-ignored)
├── .streamlit/                     # Streamlit configuration
├── requirements.txt                # Python dependencies
└── .gitmodules                     # Git submodule definitions
```

---

## Testing

Unit tests are located in `tests/` and cover:
- EXIF data extraction
- Image encoding
- Route optimization (mocked OSRM API)
- Google Maps URL generation
- GeoJSON file creation
- CLIP search with empty/invalid inputs
- Bounding box validation

Run tests with:
```bash
pytest tests/ -v
```
