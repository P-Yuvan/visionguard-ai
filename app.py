"""VisionGuard AI: local visual inspection and predictive maintenance demo."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
DATA_FILE = ROOT / "data" / "machine_sensors.csv"
CLEAN_IMAGE = ASSETS / "sample_clean_part.png"
DEFECT_IMAGE = ASSETS / "sample_defective_part.png"


def ensure_demo_data() -> None:
    if not (CLEAN_IMAGE.exists() and DEFECT_IMAGE.exists() and DATA_FILE.exists()):
        from generate_samples import generate_samples
        generate_samples()


def inspect_surface(image: Image.Image) -> tuple[np.ndarray, int, float]:
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 115)
    local = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8
    )
    mask = cv2.bitwise_or(edges, local)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        box_area = w * h
        if box_area < 24 or max(w, h) < 8:
            continue
        if w > rgb.shape[1] * 0.48 and h < 8:
            continue
        if cv2.contourArea(contour) < 2 and min(w, h) > 3:
            continue
        boxes.append((x, y, w, h))
    for x, y, w, h in boxes:
        cv2.rectangle(output, (x, y), (x + w, y + h), (64, 64, 255), 2)
    area_percent = min(100.0, sum(w * h for _, _, w, h in boxes) / (rgb.shape[0] * rgb.shape[1]) * 100)
    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB), len(boxes), area_percent


def assess_machine(temp: float, vibration: float, current: float, previous: pd.Series) -> tuple[int, str, list[str]]:
    deltas = {
        "temperature": temp - float(previous["spindle_temp_c"]),
        "vibration": vibration - float(previous["vibration_mm_s"]),
        "current": current - float(previous["motor_current_amp"]),
    }
    critical = temp > 85 or vibration > 4.5 or current > 21 or deltas["temperature"] > 12 or deltas["vibration"] > 2.0
    moderate = temp > 75 or vibration > 3.0 or current > 16 or deltas["temperature"] > 5 or deltas["vibration"] > 0.8 or deltas["current"] > 4
    risk = "CRITICAL" if critical else "MODERATE" if moderate else "LOW"
    score = 100 - max(0, temp - 65) * 0.55 - max(0, vibration - 1.5) * 7 - max(0, current - 12) * 2.5
    score -= max(0, deltas["temperature"]) * 0.55 + max(0, deltas["vibration"]) * 5 + max(0, deltas["current"]) * 1.5
    score = int(np.clip(round(score), 0, 100))
    alerts = []
    if temp > 85:
        alerts.append("spindle temperature exceeds 85°C")
    elif temp > 75:
        alerts.append("spindle temperature is elevated above 75°C")
    if vibration > 4.5:
        alerts.append("vibration exceeds 4.5 mm/s")
    elif vibration > 3.0:
        alerts.append("vibration is elevated above 3.0 mm/s")
    if current > 21:
        alerts.append("motor current exceeds 21 A")
    elif current > 16:
        alerts.append("motor current is elevated above 16 A")
    if deltas["temperature"] > 12 or deltas["vibration"] > 2:
        alerts.append("rapid temperature/vibration rise versus the previous reading")
    elif deltas["temperature"] > 5 or deltas["vibration"] > 0.8 or deltas["current"] > 4:
        alerts.append("sensor readings are rising versus the previous reading")
    return score, risk, alerts


def local_action_plan(defect_count: int, area_percent: float, temp: float, vibration: float, current: float, risk: str, alerts: list[str]) -> str:
    causes = []
    actions = []
    if defect_count and (vibration > 4.5 or risk == "CRITICAL"):
        causes.append("The surface marks and abnormal machine condition coincide; tool chatter, a worn insert, or a loose workholding setup is a leading hypothesis.")
        actions.extend(["Quarantine the inspected part and the pieces produced since the last known-good check; do not ship the lot.", "Pause the cycle safely, then inspect insert wear, tool runout, and fixture/clamping torque.", "Check spindle bearing lubrication and vibration after maintenance; run a first-piece inspection before releasing production."])
    elif defect_count:
        causes.append("Visual surface indications are present without a critical telemetry alarm; tooling wear, handling damage, or inconsistent feed may be responsible.")
        actions.extend(["Tag and segregate the failed part; inspect adjacent parts from the same interval.", "Clean the part and camera lens, then repeat inspection under consistent lighting to rule out contamination.", "Inspect the cutting edge and feed settings; verify the next first-off part against the quality standard."])
    elif risk == "CRITICAL":
        causes.append("Critical telemetry suggests a developing spindle, bearing, lubrication, or load problem; stop-and-check is safer than continuing the run.")
        actions.extend(["Pause the machine using the approved safe-stop procedure and notify the maintenance lead.", "Verify lubrication/coolant flow, spindle bearing noise, tool condition, and workholding; do not bypass guarding.", "Record the readings and restart only after the cause is corrected and a supervised test run passes."])
    elif risk == "MODERATE":
        causes.append("Readings are elevated but below the critical stop limits; rising load or early tool/bearing wear should be checked.")
        actions.extend(["Increase the inspection frequency and log the next readings against this trend.", "Check coolant flow, chip buildup, tool wear, and fixture security at the next safe opportunity.", "Schedule maintenance if the trend continues or a threshold is crossed; inspect the next part before release."])
    else:
        causes.append("No visual defect or out-of-range sensor condition is currently indicated; continue routine monitoring.")
        actions.extend(["Keep the normal inspection cadence and retain the current readings as a baseline.", "Check the tool and fixture during the next planned changeover.", "Escalate if defects recur or temperature, vibration, or current trends upward."])
    alert_text = "; ".join(alerts) if alerts else "no threshold or rapid-rise rule triggered"
    return (
        "### Root-cause assessment\n"
        + " ".join(causes)
        + f"\n\n**Evidence:** {defect_count} visual indication(s), {area_percent:.3f}% boxed area; spindle {temp:.1f}°C, vibration {vibration:.2f} mm/s, current {current:.1f} A; risk **{risk}** ({alert_text})."
        + "\n\n### Operator checklist\n"
        + "\n".join(f"{i}. {item}" for i, item in enumerate(actions[:3], 1))
        + "\n\n*Decision support only: follow site safety procedures and have a qualified operator verify the cause.*"
    )


def request_llm_plan(provider: str, api_key: str, prompt: str) -> tuple[str | None, str | None]:
    if provider == "Gemini":
        try:
            from google import genai
            from google.genai.errors import APIError
            response = genai.Client(api_key=api_key).models.generate_content(
                model="gemini-2.5-flash", contents=prompt
            )
            return (response.text or "").strip(), None
        except (ImportError, APIError) as exc:
            return None, f"Gemini request unavailable: {exc}"
    try:
        from openai import APIError, OpenAI
        response = OpenAI(api_key=api_key).responses.create(
            model="gpt-4o-mini", input=prompt
        )
        return response.output_text.strip(), None
    except (ImportError, APIError) as exc:
        return None, f"OpenAI request unavailable: {exc}"


def main() -> None:
    st.set_page_config(page_title="VisionGuard AI | Industrial Quality", page_icon="🛡️", layout="wide")
    ensure_demo_data()
    st.markdown("""
    <style>
    .stApp {background: linear-gradient(145deg,#071321 0%,#0b1c2d 52%,#10263a 100%); color:#e7eef5;}
    [data-testid="stSidebar"] {background:#0b1928; border-right:1px solid #20384c;}
    h1,h2,h3 {color:#f2f7fb!important;}
    .vg-kicker {color:#50d5c2; letter-spacing:.16em; font-size:.78rem; font-weight:700;}
    .vg-card {background:#102438; border:1px solid #26445a; border-radius:14px; padding:1rem 1.2rem;}
    .vg-pass {color:#2ee6a6; font-weight:800; border:1px solid #2ee6a6; padding:.45rem .8rem; border-radius:999px;}
    .vg-fail {color:#ff737d; font-weight:800; border:1px solid #ff737d; padding:.45rem .8rem; border-radius:999px;}
    div[data-testid="stMetric"] {background:#102438; border:1px solid #26445a; border-radius:12px; padding:1rem;}
    </style>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## 🛡️ VisionGuard AI")
        st.caption("Hexagon Hexart.in Innovation Cohort · Team HX-551")
        st.divider()
        st.markdown("### Optional diagnostic LLM")
        provider = st.selectbox("Provider", ["Gemini", "OpenAI"])
        api_key = st.text_input(f"{provider} API key (optional)", type="password", help="Key stays in this Streamlit session; it is not saved to disk.")
        st.caption("No key? The context-aware local action-plan engine is always available.")
        st.divider()
        st.caption("Prototype decision support only. Follow site safety procedures.")

    st.markdown('<div class="vg-kicker">INDUSTRIAL QUALITY + RELIABILITY</div>', unsafe_allow_html=True)
    st.title("VisionGuard AI")
    st.markdown("One connected workflow from **part inspection** to **machine health** to an **operator action plan**.")

    st.header("01 · Real-Time Visual Defect Detection")
    source = st.radio("Inspection image source", ["Built-in sample", "Upload image"], horizontal=True)
    image = None
    if source == "Built-in sample":
        sample = st.selectbox("Select a part", ["Clean Metal Plate", "Defective Metal Plate"])
        path = CLEAN_IMAGE if sample == "Clean Metal Plate" else DEFECT_IMAGE
        image = Image.open(path).convert("RGB")
    else:
        upload = st.file_uploader("Upload a JPG or PNG part image", type=["jpg", "jpeg", "png"])
        if upload:
            try:
                image = Image.open(upload).convert("RGB")
            except (OSError, ValueError) as exc:
                st.error(f"Could not read the uploaded image: {exc}")
    defect_count, area_percent = 0, 0.0
    inspection_status = "AWAITING IMAGE"
    if image is not None:
        annotated, defect_count, area_percent = inspect_surface(image)
        original_col, processed_col = st.columns(2)
        with original_col:
            st.image(image, caption="Original inspection image", width="stretch")
        with processed_col:
            st.image(annotated, caption="Detected indications · red boxes", width="stretch")
        metric_cols = st.columns(3)
        metric_cols[0].metric("Defect indications", defect_count)
        metric_cols[1].metric("Boxed area", f"{area_percent:.3f}%")
        inspection_status = "FAIL" if defect_count else "PASS"
        status = "FAIL - MICRO-DEFECT DETECTED" if defect_count else "PASS - NO DEFECTS"
        badge = "vg-fail" if defect_count else "vg-pass"
        st.markdown(f'<span class="{badge}">{status}</span>', unsafe_allow_html=True)

    st.divider()
    st.header("02 · Sensor-Based Predictive Maintenance")
    telemetry = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])
    required = {"timestamp", "spindle_temp_c", "vibration_mm_s", "motor_current_amp", "rpm"}
    if not required.issubset(telemetry.columns) or len(telemetry) < 2:
        st.error("Sensor CSV is missing required columns or readings.")
        st.stop()
    latest, previous = telemetry.iloc[-1], telemetry.iloc[-2]
    st.caption("50-point synthetic CNC/stamping telemetry trend · sliders override the latest reading")
    slider_cols = st.columns(3)
    temp = slider_cols[0].slider("Spindle Temperature °C", 20.0, 110.0, float(latest.spindle_temp_c), 0.5)
    vibration = slider_cols[1].slider("Vibration mm/s", 0.0, 10.0, float(latest.vibration_mm_s), 0.1)
    current = slider_cols[2].slider("Motor Current A", 0.0, 30.0, float(latest.motor_current_amp), 0.1)
    score, risk, alerts = assess_machine(temp, vibration, current, previous)
    active_alerts = len(alerts) + int(defect_count > 0)
    with dashboard_header:
        st.markdown('<div class="vg-kicker">INDUSTRIAL QUALITY + RELIABILITY</div>', unsafe_allow_html=True)
        st.title("VisionGuard AI — Team HX-551 (Hexagon Hexart.in Cohort)")
        st.markdown("Automated Industrial Quality Control & Predictive Maintenance System")
        kpis = st.columns(3)
        kpis[0].metric("Inspection Status", inspection_status)
        kpis[1].metric("Machine Health Score", f"{score}%")
        kpis[2].metric("Active Alerts", active_alerts)
        st.divider()

    chart_data = telemetry.set_index("timestamp")[["spindle_temp_c", "vibration_mm_s", "motor_current_amp"]].tail(50).copy()
    chart_data.loc[pd.Timestamp.now()] = [temp, vibration, current]
    st.line_chart(chart_data, height=280)
    k1, k2, k3 = st.columns(3)
    k1.metric("Machine Health Score", f"{score}%", help="Rule-based score from readings and recent changes")
    k2.metric("Failure Risk Level", risk)
    k3.metric("Threshold / rate alerts", len(alerts))
    if alerts:
        st.warning("Active signals: " + " · ".join(alerts))
    else:
        st.success("Sensor readings are within the demo's normal operating envelope.")

    st.divider()
    st.header("03 · AI Operator Troubleshooting Guide")
    auto_trigger = defect_count > 0 or risk == "CRITICAL"
    if auto_trigger:
        st.info("An inspection defect or critical sensor alert is active; a current action plan is generated automatically.")
    prompt = (
        "You are a cautious industrial maintenance assistant. Use only this evidence; do not claim certainty. "
        "Return a concise root-cause assessment and exactly three numbered, safe floor-operator actions. "
        "Mention containment when a defect exists, do not advise bypassing guards, and clearly state when to stop/escalate.\n\n"
        f"Visual indications: {defect_count}; boxed image area: {area_percent:.3f}%. "
        f"Spindle temperature: {temp:.1f} C; vibration: {vibration:.2f} mm/s; motor current: {current:.1f} A. "
        f"Health score: {score}%; risk: {risk}; sensor alerts: {alerts or 'none'}."
    )
    signature = f"{defect_count}:{area_percent:.3f}:{temp:.1f}:{vibration:.2f}:{current:.1f}:{risk}"
    auto_new = auto_trigger and st.session_state.get("auto_signature") != signature
    clicked = st.button("Generate Operator Action Plan", type="primary")
    if auto_new:
        st.session_state["auto_signature"] = signature
    if clicked or auto_new:
        if api_key:
            plan, error = request_llm_plan(provider, api_key, prompt)
            if error:
                st.warning(error + " Using the local diagnostic guide instead.")
            if not plan:
                plan = local_action_plan(defect_count, area_percent, temp, vibration, current, risk, alerts)
        else:
            plan = local_action_plan(defect_count, area_percent, temp, vibration, current, risk, alerts)
        st.session_state["action_plan"] = plan
        st.session_state["plan_signature"] = signature
    if st.session_state.get("action_plan"):
        st.markdown(st.session_state["action_plan"])
        st.caption("Always confirm findings with a qualified operator; recommendations are not a substitute for site procedures.")

    st.divider()
    st.caption("VisionGuard AI · Phase 2 Prototype · Synthetic data for demonstration; not a certified safety system.")


if __name__ == "__main__":
    main()
