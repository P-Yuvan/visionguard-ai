# VisionGuard AI

**Automated Industrial Quality Control & Predictive Maintenance System**  
Hexagon Hexart.in Innovation Cohort · **Team HX-551**

VisionGuard AI is a local-first Phase 2 prototype for small and midsize manufacturing floors. It connects a synthetic part inspection, live-adjustable machine telemetry, and a practical operator action plan in one Streamlit dashboard. No paid API key is required.

## Problem Statement

Small and midsize manufacturers often inspect parts manually and react to machine problems only after scrap, downtime, or a quality escape has occurred. Separate inspection and maintenance signals make it difficult for an operator to connect a surface defect with a machine condition quickly. Industrial vision and predictive-maintenance systems can also be costly to pilot and integrate.

## Solution Architecture

```text
Synthetic / uploaded part image ──> OpenCV preprocessing + contours ──> defect count and area
                                                                      │
Sensor CSV + live slider overrides ──> threshold and trend rules ──> health score / risk
                                                                      │
                         combined evidence ──> optional Gemini / OpenAI diagnosis
                                              └─> local rule-based action plan fallback
```

`app.py` creates any missing demo assets by invoking `generate_samples.py`, loads the 50-row sensor dataset, runs local CV and health rules, and combines both results for the diagnostic assistant. Sample outputs are generated locally and are reproducible; they are synthetic and are not manufacturing measurements.

## Features

- **Visual inspection:** choose Clean Metal Plate or Defective Metal Plate, or upload JPG/PNG. OpenCV uses grayscale conversion, Gaussian blur, Canny edges, adaptive thresholding, and contour boxes. See the annotated image, defect count, boxed area percentage, and PASS/FAIL status.
- **Predictive maintenance:** inspect the telemetry trend with `st.line_chart`; override spindle temperature, vibration, and motor current with sliders. A 0–100 machine health score and LOW/MODERATE/CRITICAL risk use limits and recent changes.
- **Executive summary:** the dashboard header surfaces inspection status, machine health, and active alert counts for a presentation-ready overview.
- **Operator action plan:** visual and sensor evidence is combined automatically. Defects and critical alerts trigger a plan; the button can generate one on demand. Optional Gemini (`gemini-2.5-flash`) and OpenAI (`gpt-4o-mini`) integrations use a password-masked sidebar key. Without a key, or when an SDK API request fails, a context-aware local checklist is used.
- **Local-first demo:** no cloud service or API key is required for the core workflow.

## Tech Stack

- Python 3.9+
- Streamlit for the interactive dashboard
- OpenCV (headless), NumPy, Pillow for image processing and synthetic images
- Pandas for sensor time series
- `google-genai` for optional Gemini; `openai` for optional OpenAI

## Local Setup

1. Clone this repository and open its folder in a terminal.
2. (Recommended) Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

On first launch the app generates any missing files under `assets/` and `data/`. To generate them manually:

```bash
python generate_samples.py
```

Generate the 1920 × 1080 architecture slide for the Phase 2 presentation with:

```bash
python generate_architecture_diagram.py
```

The diagram is saved as `assets/slide3_architecture.png` with a 16:9 aspect ratio.

Optional: enter a Gemini or OpenAI API key in the sidebar for a hosted diagnostic response. Keep keys private; do not commit them. The local rule-based action plan remains available without credentials.

## Demo Flow

1. Start with **Defective Metal Plate** to see red defect boxes and a FAIL result; switch to **Clean Metal Plate** for a PASS comparison.
2. Review the telemetry chart and move the sliders to simulate normal, moderate, and critical machine readings.
3. Compare the resulting health score and risk. The action plan updates automatically for defect/critical states, or use **Generate Operator Action Plan**.
4. Optionally upload a JPG/PNG from your own test set.

## Safety and Limitations

This prototype uses deterministic synthetic images and telemetry. Contour-based CV and simple threshold/rate rules are demonstrations, not validated production inspection or failure-prediction models. Confirm every result with qualified staff and approved site procedures. Never use the dashboard to bypass guards, interlocks, or lockout/tagout.

## Future Phase 3 Roadmap

- Connect industrial cameras and PLC/OPC UA or MQTT sensor streams with authenticated, auditable adapters.
- Build a labeled defect dataset, tune a segmentation/classification model, and validate detection precision/recall by material and lighting.
- Train and evaluate asset-specific anomaly and remaining-useful-life models using historical maintenance records.
- Add role-based access, traceable inspection records, alert routing, and integration with MES/CMMS workflows.
- Deploy with edge hardware, model monitoring, drift checks, and human-in-the-loop acceptance testing.
- Run a pilot with manufacturing partners and measure false rejects, escapes, downtime, and operator usability before production use.
