# Usage Guide

**Author: Chong Kiat Lim**

---

## Prerequisites

- Python 3.11+
- Git (with submodule support)

---

## Installation

### 1. Clone the Repository

```bash
git clone --recurse-submodules https://github.com/chonlim92/ai-workflow-scenario-mining-mapillary.git
cd ai-workflow-scenario-mining-mapillary
```

### 2. Create Virtual Environment

```bash
python -m venv .genai_workflow_venv
```

Activate the environment:
- **Windows:** `.genai_workflow_venv\Scripts\activate`
- **Linux/Mac:** `source .genai_workflow_venv/bin/activate`

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
MLY_ACCESS_TOKEN=your_mapillary_access_token_here
CLIP_MODEL_NAME=openai/clip-vit-base-patch32
```

Get your Mapillary access token from: https://www.mapillary.com/developer

---

## Running the Applications

### Unified Workflow (Recommended)

```bash
cd src
streamlit run WorkflowApp.py
```

This launches the complete 3-step workflow at `http://localhost:8502`.

![Workflow Overview](images/example_gui.jpg)

### Individual Applications

#### Step 1: Camera Data Extraction

```bash
cd src
streamlit run MapillaryDownloaderApp.py
```

#### Step 2: GenAI Image Mining (Standalone)

```bash
cd generative-ai-image-search-application
python GenAI_Image_Search_application.py
```

This launches a Gradio interface for standalone image mining.

#### Step 3: Optimal Route Generation

```bash
cd src
streamlit run GenerateOptimalRouteApp.py
```

---

## Workflow Steps

### Step 1: Download Images from Mapillary

1. Open the **Step 1: Download** tab.
2. Set the **Drive Age** (how many days back to search).
3. Set the **Destination Path** for downloaded images.
4. Pan/zoom the interactive map to your area of interest.
5. Click **Download Images from Mapillary**.
6. Wait for the download to complete. Downloaded images are geotagged with EXIF metadata.

### Step 2: Mine Scenarios with AI

1. Switch to the **Step 2: Image Mining** tab.
2. Enter a **Mining Prompt** describing the scenario (e.g., "low curb sidewalk road", "construction zone", "pedestrian crossing").
3. Adjust the **Probability Threshold** (lower = more results, higher = more precise).
4. Click **Start Image Mining**.
5. Review the results — images ranked by relevance to your prompt.

### Step 3: Generate Optimal Route

1. Switch to the **Step 3: Route Generation** tab.
2. Click **Generate Optimal Route**.
3. View the interactive map with all scenario locations and the optimized route.
4. Use the **Google Maps Link** for real-world navigation.
5. Click **Export Results (ZIP)** to download CSV, GeoJSON, and HTML files.

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Configuration

### Streamlit Settings (`.streamlit/config.toml`)

- Theme: Dark
- Port: 8502
- Headless: true (no browser auto-open)

### CLIP Model

The default model is `openai/clip-vit-base-patch32`. For better accuracy (at the cost of speed), set:

```env
CLIP_MODEL_NAME=openai/clip-vit-large-patch14
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `MLY_ACCESS_TOKEN not set` | Create `.env` file with your Mapillary token |
| `No images found` | Increase Drive Age or zoom to an area with Mapillary coverage |
| `CLIP model slow` | Ensure CUDA/GPU is available, or reduce image count |
| `OSRM route failed` | Check internet connection; OSRM public API may be rate-limited |
| `pyexiv2 import error` | Install system dependency: `libexiv2-dev` (Linux) or use pre-built wheel |
