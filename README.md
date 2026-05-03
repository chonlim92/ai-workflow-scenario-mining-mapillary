# AI Workflow: Scenario Mining from Mapillary

**Author: Chong Kiat Lim**

---

An AI-powered workflow that mines road and traffic scenarios from crowdsourced dashcam imagery (Mapillary) using Generative AI, and generates an optimal driving route to cover all discovered scenario locations.

![Workflow Overview](documents/images/example_gui.jpg)

---

## Features

- **Automated Data Extraction:** Download geotagged dashcam images from Mapillary via bounding box selection
- **AI-Powered Scenario Mining:** Use OpenAI CLIP foundation model with natural language prompts for zero-shot image classification
- **Optimal Route Generation:** Generate TSP-optimized routes via OSRM to efficiently cover all scenario locations
- **Interactive Visualization:** Folium-based maps with image popups, Google Maps links, and exportable results
- **Unified Workflow:** Single Streamlit app orchestrating all three steps with session state management

---

## Quick Start

```bash
# Clone with submodules
git clone --recurse-submodules https://github.com/chonlim92/ai-workflow-scenario-mining-mapillary.git
cd ai-workflow-scenario-mining-mapillary

# Create and activate virtual environment
python -m venv .genai_workflow_venv
.genai_workflow_venv\Scripts\activate  # Windows
# source .genai_workflow_venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Configure API token
echo MLY_ACCESS_TOKEN=your_token_here > .env

# Run the workflow
cd src
streamlit run WorkflowApp.py
```

---

## Documentation

- [Implementation Details](documents/IMPLEMENTATION.md) — Architecture, design decisions, data flow
- [Usage Guide](documents/USAGE.md) — Installation, configuration, step-by-step usage

---

## Running Tests

```bash
pytest tests/ -v
```

All 26 unit tests cover core functions including EXIF extraction, route optimization, CLIP search, and export generation.

---

## Tech Stack

| Category | Technology | Purpose |
|----------|-----------|---------|
| **Web Framework** | Streamlit | Interactive web UI for workflow steps |
| **AI/ML** | OpenAI CLIP (via HuggingFace Transformers) | Zero-shot natural language image classification |
| **Deep Learning** | PyTorch | Model inference engine (CPU/CUDA) |
| **Mapping** | Folium, Streamlit-Folium | Interactive map visualization |
| **Routing** | OSRM (Open Source Routing Machine) | Optimal route computation (TSP) |
| **Data Source** | Mapillary Graph API v4 | Crowdsourced street-level imagery |
| **Image Processing** | Pillow, pyexiv2, ExifRead | EXIF metadata read/write |
| **Geospatial** | GeoJSON | Spatial data format for routes |
| **Data Analysis** | Pandas | Tabular data handling |
| **HTTP** | Requests (with retry strategies) | API communication |
| **Configuration** | python-dotenv | Environment variable management |
| **Testing** | Pytest | Unit testing with mocking |
| **Version Control** | Git Submodules | External dependency management |
| **Alternate UI** | Gradio | Standalone CLIP mining interface |
