import warnings
from pathlib import Path
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from machine_ai import predict_all

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Groundnut Machine Intelligence",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "machine_models.joblib"
TEST_PATH = BASE_DIR / "dataset" / "machine_sensor_features_test.csv"
ASSIGNMENTS_PATH = BASE_DIR / "operator_assignments.csv"
OPERATOR_RECORDS_PATH = BASE_DIR / "operator_records.csv"
MACHINE_OPERATORS = ["Abdul Ramadhani", "Asha Mwinyi", "Juma Salum", "Halima Selemani"]

ASSIGNMENT_COLUMNS = ["Date", "Machine", "Farmer", "Phone", "Village", "Farm Acres", "Operator", "Start Time", "Status", "Notes"]
OPERATOR_RECORD_COLUMNS = ["Date", "Machine", "Farmer", "Village", "Sacks", "Kg per Sack", "Groundnuts kg", "Start Time", "End Time", "Rate per Sack", "Revenue TZS", "Amount Paid TZS", "Balance TZS", "Payment Status", "Operator", "Operator Observation"]


def load_csv_records(path, empty_columns):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame(columns=empty_columns)
    return pd.DataFrame(columns=empty_columns)


def save_csv_records(path, records):
    pd.DataFrame(records).to_csv(path, index=False)


if "machine_assignments" not in st.session_state:
    st.session_state["machine_assignments"] = load_csv_records(ASSIGNMENTS_PATH, ASSIGNMENT_COLUMNS).to_dict("records")
if "operator_records" not in st.session_state:
    st.session_state["operator_records"] = load_csv_records(OPERATOR_RECORDS_PATH, OPERATOR_RECORD_COLUMNS).to_dict("records")

SENSOR_DEFAULTS = {
    "machine_id": "M001",
    "power_source": "electric",
    "vibration_rms": 0.10,
    "vibration_mean": 0.09,
    "vibration_std": 0.03,
    "vibration_peak": 0.20,
    "temperature": 50.0,
    "temperature_change": 0.5,
    "rpm": 1400.0,
    "current": 4.0,
    "operating_hours": 100.0,
    "idle_duration": 2.0,
    "production_kg": 0.0,
    "vibration_kurtosis": 2.8,
    "vibration_dom_freq_hz": 23.5,
    "rpm_std": 50.0,
}

st.markdown("""
<style>
:root { --navy:#163A5F; --blue:#246BFD; --green:#20A66A; --yellow:#F4B400; --red:#D94C4C; --grey:#EEF2F6; }
[data-testid="stSidebar"] { background: #163A5F; }
[data-testid="stSidebar"] * { color: #FFFFFF !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: 7px 10px; border-radius: 8px; }
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) { background: rgba(255,255,255,.13); }
[data-testid="stSidebar"] hr { opacity: .15; }
.block-container { padding-top: 1.4rem; max-width: 1500px; }
.app-header { display:flex; justify-content:space-between; align-items:center; padding:8px 0 18px 0; border-bottom:1px solid #E8EDF3; }
.app-title { color:#163A5F; font-size:30px; font-weight:750; margin:0; }
.app-subtitle { color:#718096; font-size:14px; }
.status-online { background:#EAF7F1; color:#168555; border-radius:20px; padding:7px 13px; font-weight:700; font-size:13px; }
.summary-card, .machine-card, .panel { background:#FFFFFF; border:1px solid #E7ECF2; border-radius:12px; box-shadow:0 2px 10px rgba(22,58,95,.05); }
.summary-card { padding:18px 20px; min-height:118px; }
.summary-label { color:#718096; font-size:13px; font-weight:650; }
.summary-value { color:#163A5F; font-size:28px; font-weight:800; margin:4px 0 1px 0; }
.summary-note { color:#98A2B3; font-size:12px; }
.section-title { color:#163A5F; font-size:20px; font-weight:750; margin:20px 0 10px 0; }
.machine-card { padding:16px; }
.machine-card.running { border-top:5px solid #20A66A; }
.machine-card.warning { border-top:5px solid #F4B400; }
.machine-card.stopped { border-top:5px solid #8A94A6; }
.machine-name { color:#163A5F; font-weight:750; font-size:16px; }
.machine-status { float:right; border-radius:16px; padding:4px 9px; font-size:12px; font-weight:750; }
.status-running { background:#EAF7F1; color:#168555; }
.status-warning { background:#FFF7D6; color:#9A7600; }
.status-stopped { background:#EDF0F4; color:#667085; }
.sensor-value { color:#163A5F; font-size:21px; font-weight:800; margin-top:12px; }
.sensor-label { color:#8A94A6; font-size:12px; }
.alert-card { background:#FFF8E7; border-left:5px solid #F4B400; border-radius:8px; padding:14px 16px; margin-bottom:8px; }
.alert-card.red { background:#FFF1F1; border-left-color:#D94C4C; }
.alert-card.green { background:#EFF8F4; border-left-color:#20A66A; }
.sample-note { color:#8A94A6; font-size:12px; margin-top:8px; }
.metric-box { background:#F8FAFC; border-radius:8px; padding:12px; }
.brand-header { background:linear-gradient(135deg,#163A5F,#246BFD); color:white; border-radius:14px; padding:22px 26px; margin-bottom:16px; }
.brand-header h1 { color:white; font-size:44px; line-height:1.05; margin:0 0 6px 0; letter-spacing:.5px; }
.brand-header .tagline { color:#DDE9F7; font-size:16px; font-weight:750; letter-spacing:1.2px; }
.brand-header .contact { color:#EFF5FC; font-size:13px; margin-top:6px; }
.skyverse-button button { background:#163A5F !important; color:white !important; border:none !important; border-radius:8px !important; }
.location-label { color:#718096; font-size:12px; margin-top:11px; }
.location-label b { color:#163A5F; }
.info-box { background:#F7F9FC; border:1px solid #E7ECF2; border-radius:10px; padding:16px; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background:#DCEBFF !important; border:1px solid #246BFD !important; border-radius:8px !important; }
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] div { color:#163A5F !important; }
[data-testid="stSidebar"] [data-baseweb="select"] svg { fill:#246BFD !important; color:#246BFD !important; }
[data-testid="stSidebar"] [data-baseweb="select"] [role="combobox"] { color:#246BFD !important; }
[data-testid="stSidebar"] [data-baseweb="select"] [aria-selected="true"] { color:#246BFD !important; }
.selected-data-source { color: #20A66A; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_test_data():
    return pd.read_csv(TEST_PATH) if TEST_PATH.exists() else pd.DataFrame()


def prepare_raw(df):
    df = df.copy()
    if "timestamp" not in df:
        df["timestamp"] = pd.Timestamp.now()
    if "session_id" not in df:
        df["session_id"] = "manual-session"
    for column, default in SENSOR_DEFAULTS.items():
        if column not in df:
            df[column] = default
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce").fillna(pd.Timestamp.now())
    return df


def summary_card(label, value, note):
    st.markdown(f'''<div class="summary-card"><div class="summary-label">{label}</div>
    <div class="summary-value">{value}</div><div class="summary-note">{note}</div></div>''', unsafe_allow_html=True)


def get_mock_trend(points=24):
    x = pd.date_range(end=pd.Timestamp.now(), periods=points, freq="min")
    return pd.DataFrame({
        "Time": x,
        "Vibration RMS": np.clip(np.random.default_rng(42).normal(0.11, 0.018, points), 0.05, 0.25),
        "Temperature": np.clip(np.random.default_rng(43).normal(64, 5, points), 35, 95),
        "RPM": np.clip(np.random.default_rng(44).normal(1420, 55, points), 0, 1800),
    }).set_index("Time")


def generate_live_demo(machine_id="M001", power_source="electric", points=20):
    """Generate a short, changing sensor stream for UI/AI prototype demonstrations."""
    seed = {"M001": 11, "M002": 22, "M003": 33, "M004": 44}.get(machine_id, 55)
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(end=pd.Timestamp.now(), periods=points, freq="s")
    rows = []

    rpm = 1450.0
    temperature = 58.0
    operating_hours = 1240.0

    for i, timestamp in enumerate(timestamps):
        cycle = np.sin(i / 3.0)
        if i > points * 0.55:
            rpm -= rng.uniform(8, 18)
            temperature += rng.uniform(0.2, 0.8)
            vibration_rms = rng.normal(0.16, 0.018)
        else:
            rpm += rng.normal(0, 12)
            temperature += rng.normal(0.08, 0.12)
            vibration_rms = rng.normal(0.105, 0.012)

        rpm = float(np.clip(rpm + cycle * 8, 0, 1800))
        temperature = float(np.clip(temperature, 30, 95))
        vibration_peak = float(max(vibration_rms * 1.8 + rng.uniform(0.01, 0.04), 0.05))
        operating_hours += 1 / 3600

        rows.append({
            "timestamp": timestamp,
            "machine_id": machine_id,
            "session_id": f"live-demo-{machine_id}",
            "power_source": power_source,
            "vibration_rms": round(vibration_rms, 5),
            "vibration_mean": round(max(vibration_rms - rng.uniform(0.01, 0.025), 0.01), 5),
            "vibration_std": round(rng.normal(0.035, 0.005), 5),
            "vibration_peak": round(vibration_peak, 5),
            "temperature": round(temperature, 3),
            "temperature_change": round(rng.normal(0.25 if i < points * 0.55 else 0.55, 0.15), 3),
            "rpm": round(rpm, 2),
            "rpm_std": round(rng.normal(55 if i < points * 0.55 else 90, 12), 2),
            "current": round(rng.normal(4.2 if power_source == "electric" else 0, 0.12), 3),
            "operating_hours": round(operating_hours, 4),
            "idle_duration": 1 if rpm > 700 else 8,
            "production_kg": round(rng.uniform(0.30, 0.55), 3),
            "vibration_kurtosis": round(rng.normal(3.0 if i < points * 0.55 else 4.2, 0.25), 4),
            "vibration_dom_freq_hz": round(rpm / 60 + rng.normal(0, 0.8), 3),
            "machine_state": "working" if rpm > 700 else "idle",
        })
    return pd.DataFrame(rows)


# Sidebar navigation
# Process any pending page switch before instantiating the keyed radio widget.
if st.session_state.pop("switch_to_ai", False):
    st.session_state["nav_page"] = "AI Insights"

st.sidebar.markdown("### Groundnut Machine Intelligence")
st.sidebar.markdown("**System Online**")
st.sidebar.divider()
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Machines", "Live Sensor Data", "AI Insights", "Production", "Sacks Detection", "Machine Operator", "Maintenance & Reports"],
    key="nav_page",
    label_visibility="collapsed",
)

st.sidebar.markdown("### Data Source")
data_mode = st.sidebar.selectbox("Select data source", ["Illustrative demo", "Live Sensor Demo", "Test dataset", "Upload CSV", "Manual reading"])
raw = None

if data_mode == "Live Sensor Demo":
    live_machine = st.sidebar.selectbox("Demo machine", ["M001", "M002", "M003", "M004"])
    live_source = st.sidebar.selectbox("Power source", ["electric", "diesel", "petrol"])
    live_points = st.sidebar.slider("Sensor readings", 5, 60, 20)
    raw = generate_live_demo(live_machine, live_source, live_points)
    st.sidebar.success(f"Generated {live_points} changing live sensor readings")

elif data_mode == "Test dataset":
    test_df = load_test_data()
    if test_df.empty:
        st.sidebar.error("Test dataset not found")
    else:
        row_count = st.sidebar.slider("Rows to analyze", 1, min(228, len(test_df)), 30)
        raw = test_df.head(row_count)

elif data_mode == "Upload CSV":
    uploaded = st.sidebar.file_uploader("Upload sensor CSV", type=["csv"])
    if uploaded:
        raw = pd.read_csv(uploaded)
        st.sidebar.success(f"Loaded {len(raw)} rows")

elif data_mode == "Manual reading":
    with st.sidebar.expander("Enter sensor reading", expanded=True):
        machine_id = st.selectbox("Machine", ["M001", "M002", "M003", "M004"])
        power_source = st.selectbox("Power source", ["electric", "diesel", "petrol"])
        temperature = st.number_input("Temperature °C", 0.0, 300.0, 65.0)
        rpm = st.number_input("RPM", 0.0, 100000.0, 1450.0)
        vibration_rms = st.number_input("Vibration RMS", 0.0, 100.0, 0.11)
        vibration_peak = st.number_input("Vibration peak", 0.0, 100.0, 0.20)
        current = st.number_input("Current A", 0.0, 1000.0, 4.2)
        operating_hours = st.number_input("Operating hours", 0.0, 100000.0, 1240.0)
    raw = pd.DataFrame([{
        "timestamp": pd.Timestamp.now(), "machine_id": machine_id, "session_id": "manual-session",
        "power_source": power_source, "temperature": temperature, "rpm": rpm,
        "vibration_rms": vibration_rms, "vibration_peak": vibration_peak, "current": current,
        "operating_hours": operating_hours,
    }])

run_prediction = st.sidebar.button("Run AI Analysis", type="primary", use_container_width=True)

try:
    bundle = load_model()
except Exception as exc:
    st.error(f"Model bundle could not be loaded: {exc}")
    st.stop()

if run_prediction:
    if raw is None:
        st.warning("Select a live data source or upload sensor data before running analysis.")
    else:
        try:
            with st.spinner("Analyzing sensor patterns..."):
                st.session_state["prediction_result"] = predict_all(bundle, prepare_raw(raw))
                st.session_state["prediction_mode"] = data_mode
            st.session_state["switch_to_ai"] = True
            st.rerun()
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

result = st.session_state.get("prediction_result")

# Header
st.markdown('''<div class="brand-header"><h1>SKYVERSE SOLUTIONS</h1>
<div class="tagline">FROM FARM STRUGGLES, TO FARMER SUCCESS</div>
<div class="contact">Arusha, Tanzania &nbsp; | &nbsp; +255 760 804 371</div></div>''', unsafe_allow_html=True)
current_date = datetime.now().strftime("%d %B %Y")
st.markdown(f'''<div class="app-header"><div>
<div class="app-title">Groundnut Machine Intelligence</div>
<div class="app-subtitle">Overview / {current_date}</div></div>
<div class="status-online">● System Online</div></div>''', unsafe_allow_html=True)

# SKYVERSE ABOUT DIALOG
@st.dialog("Skyverse Solutions — About the Prototype", width="large")
def show_skyverse_about():
    st.markdown("### SKYVERSE SOLUTIONS")
    st.markdown("**FROM FARM STRUGGLES, TO FARMER SUCCESS**  \nArusha, Tanzania | +255 760 804 371")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### The Problem")
        st.write("Manual labor is used by 99% of 200,000+ peanut farmers during post-harvest processing. Physical exhaustion limits productivity and time for other activities. Post-harvest losses reach about 30%, while high labor costs contribute to child labor and school absenteeism.")
    with c2:
        st.markdown("#### The Skyverse Solution")
        st.write("The Cham bua Karanga groundnut processing machine separates bundles faster and with fewer operators. It supports a 7.5 HP engine or electric motor, with the goal of preventing at least 10% of post-harvest losses and helping keep children in school.")

    st.markdown("#### The Challenge This AI System Solves")
    st.write("Machine facilitators could not schedule, locate, or bill machines fairly because they had no live information about machine location, operating time, production, or maintenance. Manual notebooks and phone calls caused delays, missed records, idle time, and lost income as the fleet grew.")

    st.markdown("#### Prototype AI Models")
    st.write("The prototype uses five AI models that work together:")
    st.markdown("""
    - **Machine Behaviour Recognition:** Classifies the machine's current state (Working, Idle, Stopped, Abnormal).
    - **Anomaly Detection:** Identifies unusual patterns in sensor data that may indicate a problem.
    - **Workload Estimation:** Predicts the amount of groundnuts being processed and assigns a load level (Idle, Low, Medium, High).
    - **Predictive Maintenance:** Estimates the likelihood of different types of faults and suggests maintenance actions.
    - **Temperature Forecast & Recommendation:** Predicts temperature changes and provides operating recommendations based on multiple factors.
    """)

    st.markdown("#### AI Prototype Details")
    st.markdown("""
    These models work together to interpret sensor readings. The result is decision support for the operator, not a physical diagnosis or a replacement for a technician.
    """)

    with st.expander("1. Machine Behaviour Recognition — What is the machine doing?", expanded=True):
        st.write("This model looks at vibration, temperature, RPM, electrical current, temperature changes, and recent activity to classify the machine as Working, Idle, Stopped, or Abnormal.")
        st.write("For example, steady RPM and normal vibration may indicate working. Very low RPM may indicate idle or stopped operation. A combination that does not match normal operation may indicate abnormal behavior.")

    with st.expander("2. Anomaly Detection — Is the machine behaving unusually?"):
        st.write("This model compares current sensor patterns with patterns learned from normal operation. It gives an anomaly score from low to high.")
        st.write("It examines several readings together. High temperature alone may not be serious, but rising temperature combined with high vibration and unstable RPM is more concerning.")
        st.write("The score is an early warning, not proof of a broken part. It tells staff that a closer check is needed.")

    with st.expander("3. Workload Estimation — How much work is it doing?"):
        st.write("This model estimates processed groundnut workload in kilograms and converts the estimate into Idle, Low, Medium, or High load.")
        st.write("It uses RPM, current, vibration, temperature, and operating pattern. For example, stable RPM and normal current may indicate medium workload, while very low RPM may indicate little or no active processing.")
        st.write("This supports production planning and future billing records. The planned sack-counting camera will later provide direct sack counts.")

    with st.expander("4. Predictive Maintenance — What may need attention?"):
        st.write("This model predicts a likely fault type, severity level, early-warning probability, and suggested maintenance action.")
        st.write("Possible fault examples include bearing wear, belt slip, imbalance, looseness, overheating, or overload/jam. The model can suggest inspection, lubrication and cooling service, belt tightening, rebalancing, bolt tightening, or clearing a jam.")
        st.write("A prediction is evidence for prioritizing inspection. Only a qualified technician can confirm the physical cause and complete maintenance safely.")

    with st.expander("5. Temperature Forecast and Operating Recommendation — What should happen next?"):
        st.write("This model forecasts temperature change for the next 30 seconds and combines that result with workload, anomaly score, machine behavior, and maintenance signals.")
        st.write("It uses learned safe and warning limits for each machine to recommend Continue, Monitor, Rest Then Resume, Reduce Load and Inspect, or Stop and Maintain.")
        st.write("For example, normal sensors may result in Continue, while rapidly rising temperature and a high anomaly score may result in Stop and Maintain or Reduce Load and Inspect.")

    st.markdown("#### How the Five Models Work Together")
    st.write("First, the dashboard prepares and organizes the sensor readings. Second, each model provides an answer for one part of the situation: behavior, anomaly status, workload, maintenance, and temperature guidance. Finally, the dashboard combines those answers so an operator sees the complete picture in one place.")

    st.markdown("#### What Data the Models Use")
    st.write("The prototype uses temperature, temperature change, RPM, electrical current, vibration RMS and peak, vibration variation, operating hours, idle duration, dominant vibration frequency, and machine/session information. Known fault labels and maintenance results are used during model development, but the predictions do not simply repeat those labels.")

    st.markdown("#### Current Limitations")
    st.write("The system is decision support. It may give incorrect or uncertain results if sensors are faulty, data is missing, readings are outside normal training conditions, or the machine is different from the training fleet. Real field use requires calibration, careful testing, human review, and confirmation by a trained technician.")

    # OVERVIEW
if page == "Overview":
    operator_records_df = pd.DataFrame(st.session_state["operator_records"])
    assignments_df = pd.DataFrame(st.session_state["machine_assignments"])

    latest_assignment_by_machine = {}
    if not assignments_df.empty:
        for machine_id in ["M001", "M002", "M003", "M004"]:
            machine_rows = assignments_df[assignments_df["Machine"] == machine_id]
            if not machine_rows.empty:
                latest_assignment_by_machine[machine_id] = machine_rows.iloc[-1]

    today = pd.Timestamp.now().strftime("%Y-%m-%d")
    if not operator_records_df.empty:
        today_records = operator_records_df[pd.to_datetime(operator_records_df["Date"], errors="coerce").dt.strftime("%Y-%m-%d") == today]
        today_sacks = int(today_records["Sacks"].sum()) if not today_records.empty else int(operator_records_df["Sacks"].sum())
        today_kg = float(today_records["Groundnuts kg"].sum()) if not today_records.empty else float(operator_records_df["Groundnuts kg"].sum())
        active_alert_count = int((operator_records_df["Operator Observation"].fillna("").str.len() > 0).sum())
    else:
        today_sacks, today_kg, active_alert_count = 0, 0.0, 0

    c1, c2, c3, c4 = st.columns(4)
    with c1: summary_card("TOTAL MACHINES", "3", "Registered machines")
    with c2: summary_card("RUNNING MACHINES", "2", "Illustrative status")
    with c3: summary_card("TODAY'S PRODUCTION", f"{today_sacks:,} sacks", f"Approx. {today_kg:.0f} kg groundnuts")
    with c4: summary_card("ACTIVE ALERTS", str(active_alert_count), "Requires attention")

    st.markdown('<div class="section-title">Machine Overview</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1:
        m1_village = latest_assignment_by_machine.get("M001", {}).get("Village", "Unknown village")
        m1_farmer = latest_assignment_by_machine.get("M001", {}).get("Farmer", "Unassigned")
        st.markdown(f'''<div class="machine-card running"><div><span class="machine-name">Machine 01</span><span class="machine-status status-running">Running</span></div><div class="location-label">Current location: <b>{m1_village}</b></div><div class="location-label">Assigned farmer: <b>{m1_farmer}</b></div><div style="display:grid;grid-template-columns:1fr 1fr"><div><div class="sensor-value">1,450 RPM</div><div class="sensor-label">Rotation speed</div></div>
        <div><div class="sensor-value">65°C</div><div class="sensor-label">Temperature</div></div></div></div>''', unsafe_allow_html=True)
    with m2:
        m2_village = latest_assignment_by_machine.get("M002", {}).get("Village", "Unknown village")
        m2_farmer = latest_assignment_by_machine.get("M002", {}).get("Farmer", "Unassigned")
        st.markdown(f'''<div class="machine-card warning"><div><span class="machine-name">Machine 02</span><span class="machine-status status-warning">Warning</span></div><div class="location-label">Current location: <b>{m2_village}</b></div><div class="location-label">Assigned farmer: <b>{m2_farmer}</b></div><div style="display:grid;grid-template-columns:1fr 1fr"><div><div class="sensor-value">1,200 RPM</div><div class="sensor-label">Rotation speed</div></div>
        <div><div class="sensor-value">82°C</div><div class="sensor-label">Temperature</div></div></div></div>''', unsafe_allow_html=True)
    with m3:
        m3_village = latest_assignment_by_machine.get("M003", {}).get("Village", "Unknown village")
        m3_farmer = latest_assignment_by_machine.get("M003", {}).get("Farmer", "Unassigned")
        st.markdown(f'''<div class="machine-card stopped"><div><span class="machine-name">Machine 03</span><span class="machine-status status-stopped">Stopped</span></div><div class="location-label">Current location: <b>{m3_village}</b></div><div class="location-label">Assigned farmer: <b>{m3_farmer}</b></div><div style="display:grid;grid-template-columns:1fr 1fr"><div><div class="sensor-value">0 RPM</div><div class="sensor-label">Rotation speed</div></div>
        <div><div class="sensor-value">32°C</div><div class="sensor-label">Temperature</div></div></div></div>''', unsafe_allow_html=True)

    left, right = st.columns([2.1, 1])
    with left:
        st.markdown('<div class="section-title">Sensor Trends</div>', unsafe_allow_html=True)
        st.caption("Illustrative sensor values — not actual machine readings")
        trend = get_mock_trend()
        st.line_chart(trend[["Vibration RMS", "Temperature"]], height=310)
    with right:
        st.markdown('<div class="section-title">AI Alerts</div>', unsafe_allow_html=True)
        st.markdown('''<div class="alert-card"><b>Unusual vibration detected</b><br><span>Machine 02</span><br><small>Requires inspection review</small></div>
        <div class="alert-card green"><b>Machine 01 operating normally</b><br><small>No anomaly detected</small></div>
        <div class="alert-card red"><b>High temperature warning</b><br><small>Machine 02 — 82°C</small></div>''', unsafe_allow_html=True)

    st.markdown('<div class="skyverse-button">', unsafe_allow_html=True)
    if st.button("Learn about Skyverse Solutions and this AI prototype", use_container_width=False):
        show_skyverse_about()
    st.markdown('</div>', unsafe_allow_html=True)

# MACHINES
elif page == "Machines":
    st.markdown('<div class="section-title">Machine Status Monitoring</div>', unsafe_allow_html=True)
    machine = st.selectbox("Select machine", ["Machine 01 — M001", "Machine 02 — M002", "Machine 03 — M003"])

    if "02" in machine:
        status, rpm, temp, label = "Warning", 1200, 82, "Inspect elevated temperature and vibration"
    elif "03" in machine:
        status, rpm, temp, label = "Stopped", 0, 32, "No operating activity"
    else:
        status, rpm, temp, label = "Working", 1450, 65, "Operating within illustrative limits"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Machine Status", status)
    c2.metric("Rotation Speed", f"{rpm:,} RPM")
    c3.metric("Temperature", f"{temp} °C")
    c4.metric("Inspection", "Due in 2 days")
    st.info(label)

    st.markdown('<div class="section-title">Machine Details</div>', unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    with d1:
        st.dataframe(pd.DataFrame({
            "Machine Detail": ["Machine ID", "Current Location", "Power Source", "Operating Hours", "Current Load", "Last Inspection"],
            "Value": [machine.split("—")[-1].strip(), "Kondoa village", "Electric", "124.5 hours", "Medium", "18 Nov 2026"],
        }), use_container_width=True, hide_index=True)
    with d2:
        trend = get_mock_trend(18)
        st.line_chart(trend[["RPM", "Temperature"]], height=260)

# LIVE SENSOR DATA
elif page == "Live Sensor Data":
    st.markdown('<div class="section-title">Live Sensor Monitoring</div>', unsafe_allow_html=True)

    demo_machine = st.session_state.get("live_demo_machine", "M001")
    if data_mode == "Live Sensor Demo":
        demo_machine = live_machine

    st.caption("Live prototype mode — generated sensor readings simulate IoT data and are clearly not real measurements")

    start_live = st.button("▶ Start Live Sensor Demo", type="primary")

    if start_live:
        live_placeholder = st.empty()
        for i in range(4, 21):
            live_data = generate_live_demo(demo_machine, "electric", i)
            live_result = predict_all(bundle, prepare_raw(live_data))
            latest = live_result.iloc[-1]

            trend = live_data.set_index("timestamp")[["vibration_rms", "temperature", "rpm"]].copy()
            trend.columns = ["Vibration RMS", "Temperature", "RPM"]

            with live_placeholder.container():
                st.markdown(f"**Streaming {demo_machine} — reading {i}/20**")
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Vibration RMS", f'{live_data.iloc[-1]["vibration_rms"]:.3f} mm/s', "Generated")
                s2.metric("Temperature", f'{latest["temperature"]:.1f} °C')
                s3.metric("RPM", f'{latest["rpm"] if "rpm" in latest else live_data.iloc[-1]["rpm"]:,.0f}', latest["behaviour"])
                s4.metric("Anomaly Score", f'{latest["anomaly_prob"]:.1%}')

                t1, t2 = st.columns(2)
                with t1:
                    st.line_chart(trend[["Vibration RMS", "Temperature"]], height=280)
                with t2:
                    st.line_chart(trend[["RPM"]], height=280)

            time.sleep(0.8)

        st.success("Live sensor demo complete — select Run AI Analysis to keep the generated readings in AI Insights")
        st.session_state["prediction_result"] = live_result
        st.session_state["live_demo_machine"] = demo_machine
    else:
        if data_mode == "Live Sensor Demo" and raw is not None:
            trend = raw.set_index("timestamp")[["vibration_rms", "temperature", "rpm"]].copy()
            trend.columns = ["Vibration RMS", "Temperature", "RPM"]
            latest = raw.iloc[-1]
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Vibration RMS", f'{latest["vibration_rms"]:.3f} mm/s')
            s2.metric("Temperature", f'{latest["temperature"]:.1f} °C')
            s3.metric("RPM", f'{latest["rpm"]:,.0f}')
            s4.metric("Data Source", "Generated Demo")
            t1, t2 = st.columns(2)
            with t1:
                st.line_chart(trend[["Vibration RMS", "Temperature"]], height=280)
            with t2:
                st.line_chart(trend[["RPM"]], height=280)
        else:
            trend = get_mock_trend()
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Vibration RMS", "0.11 mm/s", "+0.02")
            s2.metric("Temperature", "65 °C", "+3 °C")
            s3.metric("RPM", "1,450", "Stable")
            s4.metric("Current", "4.2 A", "Normal")
            t1, t2 = st.columns(2)
            with t1:
                st.line_chart(trend[["Vibration RMS", "Temperature"]], height=280)
            with t2:
                st.line_chart(trend[["RPM"]], height=280)

    st.markdown('<div class="section-title">Sensor Status</div>', unsafe_allow_html=True)
    status_data = raw if data_mode == "Live Sensor Demo" and raw is not None else pd.DataFrame({
        "Sensor": ["Vibration RMS", "Vibration peak", "Temperature", "Proximity / RPM", "Current"],
        "Latest reading": ["0.11", "0.20", "65°C", "1,450 RPM", "4.2 A"],
        "Status": ["Normal", "Normal", "Warning watch", "Normal", "Normal"],
        "Data source": ["Sample", "Sample", "Sample", "Sample", "Sample"],
    })
    if data_mode == "Live Sensor Demo" and raw is not None:
        last = raw.iloc[-1]
        status_data = pd.DataFrame({
            "Sensor": ["Vibration RMS", "Vibration peak", "Temperature", "Proximity / RPM", "Current"],
            "Latest reading": [f'{last["vibration_rms"]:.3f}', f'{last["vibration_peak"]:.3f}', f'{last["temperature"]:.1f} °C', f'{last["rpm"]:,.0f} RPM', f'{last["current"]:.2f} A'],
            "Status": ["Generated", "Generated", "Generated", "Generated", "Generated"],
            "Data source": ["Live Sensor Demo"] * 5,
        })
    st.dataframe(status_data, use_container_width=True, hide_index=True)

# AI INSIGHTS
elif page == "AI Insights":
    st.markdown('<div class="section-title">AI Insights and Anomaly Detection</div>', unsafe_allow_html=True)

    if result is not None:
        latest = result.iloc[-1]
        st.markdown('<div class="section-title">AI Prediction Results</div>', unsafe_allow_html=True)

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.metric("1. Machine Behaviour", str(latest["behaviour"]).title())
        with r2:
            condition = "Anomaly Detected" if int(latest["anomaly_flag"]) else "Normal"
            st.metric("2. Anomaly Detection", condition, f'{latest["anomaly_prob"]:.1%} score')
        with r3:
            st.metric("3. Workload & Load", f'{latest["workload_kg"]:.3f} kg', latest["load_level"])
        with r4:
            st.metric("4. Predicted Fault", str(latest["fault_pred"]).replace("_", " ").title(), f'Severity {latest["severity_pred"]:.1%}')

        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Early Warning", f'{latest["early_warning_prob"]:.1%}')
        f2.metric("Maintenance Action", str(latest["maintenance_action"]).replace("_", " ").title())
        f3.metric("Temperature Forecast Δ", f'{latest["temp_delta_pred"]:+.2f} °C')
        f4.metric("Inspection Due", "Yes" if int(latest["routine_inspection_due"]) else "No")

        recommendation = str(latest["recommendation"])
        recommendation_color = "#D94C4C" if recommendation == "STOP_AND_MAINTAIN" else ("#F4B400" if recommendation in ("REDUCE_LOAD_AND_INSPECT", "REST_THEN_RESUME") else "#20A66A")
        st.markdown(f'<div style="padding:14px 16px;border-left:6px solid {recommendation_color};background:#F7F9FC;border-radius:8px"><b>5. Operating Recommendation:</b> {recommendation}<br>{latest["advice"]}</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-title">Complete Prediction Data</div>', unsafe_allow_html=True)
        st.dataframe(result, use_container_width=True, hide_index=True)
        st.download_button("Download complete prediction results", result.to_csv(index=False).encode("utf-8"), "machine_predictions.csv", "text/csv")
    else:
        st.info("Select a data source from the sidebar and click **Run AI Analysis**.")

        c1, c2, c3 = st.columns(3)
        c1.metric("Machine Condition", "Awaiting analysis")
        c2.metric("Anomaly Score", "—")
        c3.metric("Detected Time", "—")
        st.markdown('''<div class="alert-card"><b>Machine 02 – Illustrative AI Analysis</b><br>
        <span style="font-size:20px;font-weight:800">Elevated vibration</span><br>
        Vibration is higher than the learned normal operating pattern.<br><b>Recommended action:</b> Inspect machine</div>''', unsafe_allow_html=True)

# PRODUCTION
elif page == "Production":
    records_df = pd.DataFrame(st.session_state["operator_records"])
    total_sacks = int(records_df["Sacks"].sum()) if not records_df.empty and "Sacks" in records_df else 0
    total_kg = float(records_df["Groundnuts kg"].sum()) if not records_df.empty and "Groundnuts kg" in records_df else 0.0
    st.markdown('<div class="section-title">Production Monitoring</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sacks Processed", f"{total_sacks:,}")
    c2.metric("Groundnuts Processed", f"{total_kg:,.0f} kg")
    c3.metric("Production Rate", "156 kg/hour", "Illustrative")
    c4.metric("Machine Operating Hours", "124 h", "Illustrative")

    left, right = st.columns([2, 1])
    with left:
        st.markdown('<div class="section-title">Daily Production</div>', unsafe_allow_html=True)
        production = pd.DataFrame({
            "Time": ["08:00", "09:00", "10:00", "11:00", "12:00", "13:00", "14:00"],
            "Production kg": [120, 180, 210, 205, 190, 175, 170],
        }).set_index("Time")
        st.bar_chart(production, height=300)
    with right:
        st.markdown('<div class="section-title">Availability</div>', unsafe_allow_html=True)
        st.metric("Operating Time", "82%")
        st.metric("Idle Time", "12%")
        st.metric("Maintenance Downtime", "6%")

    st.caption("Production values shown here are illustrative until real production records are connected.")

# MAINTENANCE & REPORTS
elif page == "Maintenance & Reports":
    st.markdown('<div class="section-title">Maintenance and Reports</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Maintenance History", "Inspection Schedule", "Export Reports"])
    with tab1:
        st.dataframe(pd.DataFrame({
            "Date": ["28 Nov 2026", "18 Nov 2026", "02 Nov 2026"],
            "Machine": ["M002", "M001", "M003"],
            "Problem": ["Elevated vibration", "Routine inspection", "Belts inspected"],
            "Action": ["Pending technician review", "No fault found", "Tension adjusted"],
            "Status": ["Open", "Completed", "Completed"],
        }), use_container_width=True, hide_index=True)
    with tab2:
        st.dataframe(pd.DataFrame({
            "Machine": ["M001", "M002", "M003"],
            "Next Inspection": ["08 Dec 2026", "09 Dec 2026", "16 Dec 2026"],
            "Priority": ["Medium", "High", "Low"],
            "Last Downtime": ["2.1 hours", "4.5 hours", "1.2 hours"],
        }), use_container_width=True, hide_index=True)
    with tab3:
        st.write("Export dashboard records for management or maintenance review.")
        report_df = pd.DataFrame({
            "Report Type": ["Machine status", "AI analysis", "Production", "Maintenance history"],
            "Format": ["CSV", "CSV", "CSV", "CSV"],
        })
        st.dataframe(report_df, use_container_width=True, hide_index=True)
        st.download_button("Download maintenance report", report_df.to_csv(index=False), "maintenance_report.csv", "text/csv")

# SACKS DETECTION
elif page == "Sacks Detection":
    st.markdown('<div class="section-title">Sacks Detection</div>', unsafe_allow_html=True)

    b1, b2 = st.columns([2, 1])
    with b1:
        st.markdown("""
        <div class="info-box" style="min-height:260px;display:flex;flex-direction:column;justify-content:center;text-align:center">
            <div style="font-size:52px">📦</div>
            <h2 style="color:#163A5F;margin:8px 0">Computer Vision Sack Counting</h2>
            <p style="color:#718096;font-size:16px">Detect and count the number of groundnut sacks processed by each machine.</p>
            <div style="display:inline-block;margin:8px auto;background:#FFF7D6;color:#9A7600;border-radius:20px;padding:8px 16px;font-weight:800">COMING SOON</div>
        </div>
        """, unsafe_allow_html=True)

    with b2:
        st.markdown('<div class="section-title">Planned Features</div>', unsafe_allow_html=True)
        st.markdown("""
        - Camera or CCTV integration
        - Automatic sack detection
        - Sack count for each machine
        - Processing time and production tracking
        - Daily, weekly, and monthly reports
        - Export for billing and management
        """)

    st.markdown('<div class="section-title">Prototype Preview</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Machine 01 — M001", "— sacks", "Coming soon")
    c2.metric("Machine 02 — M002", "— sacks", "Coming soon")
    c3.metric("Machine 03 — M003", "— sacks", "Coming soon")

# MACHINE OPERATOR
elif page == "Machine Operator":
    st.markdown('<div class="section-title">Machine Operator Workspace</div>', unsafe_allow_html=True)
    st.caption("Record where each machine is assigned and document completed groundnut processing work.")

    assignment_tab, service_tab, history_tab = st.tabs(["Assign Machine", "Record Work & Revenue", "Operator Records"])

    with assignment_tab:
        st.markdown('<div class="section-title">Assign Machine to a Farmer</div>', unsafe_allow_html=True)
        a1, a2, a3 = st.columns(3)
        with a1:
            assigned_machine = st.selectbox("Machine", ["M001", "M002", "M003", "M004"], key="assignment_machine")
            farmer_name = st.text_input("Farmer name", key="assignment_farmer")
            farmer_phone = st.text_input("Farmer phone number", key="assignment_phone")
        with a2:
            village = st.text_input("Village / location", value="Kondoa village", key="assignment_village")
            farm_size = st.number_input("Farm size (acres)", 0.0, 10000.0, 2.0, key="assignment_acres")
            operator_name = st.selectbox("Machine operator", MACHINE_OPERATORS, key="assignment_operator")
        with a3:
            assignment_date = st.date_input("Assignment date", key="assignment_date")
            start_time = st.time_input("Start time", key="assignment_start")
            assignment_status = st.selectbox("Assignment status", ["Assigned", "On the way", "Working", "Completed", "Cancelled"], key="assignment_status")

        assignment_notes = st.text_area("Assignment or farmer instructions", key="assignment_notes")
        if st.button("Save Machine Assignment", type="primary", use_container_width=True):
            if not farmer_name.strip() or not operator_name.strip():
                st.warning("Enter both the farmer name and machine operator.")
            else:
                st.session_state["machine_assignments"].append({
                    "Date": str(assignment_date),
                    "Machine": assigned_machine,
                    "Farmer": farmer_name.strip(),
                    "Phone": farmer_phone.strip(),
                    "Village": village.strip(),
                    "Farm Acres": farm_size,
                    "Operator": operator_name.strip(),
                    "Start Time": str(start_time),
                    "Status": assignment_status,
                    "Notes": assignment_notes.strip(),
                })
                save_csv_records(ASSIGNMENTS_PATH, st.session_state["machine_assignments"])
                st.success(f"{assigned_machine} assigned to {farmer_name.strip()} in {village.strip()}.")

    with service_tab:
        st.markdown('<div class="section-title">Record Completed Processing Work</div>', unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        with r1:
            record_machine = st.selectbox("Machine", ["M001", "M002", "M003", "M004"], key="record_machine")
            record_farmer = st.text_input("Farmer / customer name", key="record_farmer")
            record_village = st.text_input("Village", value="Kondoa village", key="record_village")
        with r2:
            service_date = st.date_input("Service date", key="record_date")
            sacks = st.number_input("Number of sacks processed", 0, 100000, 50, key="record_sacks")
            kg_per_sack = st.number_input("Kilograms per sack", 1.0, 200.0, 50.0, key="record_kg_sack")
        with r3:
            start_hour = st.time_input("Work start", key="record_start")
            end_hour = st.time_input("Work end", key="record_end")
            rate_per_sack = st.number_input("Revenue per sack (TZS)", 0.0, 1000000.0, 4900.0, key="record_rate")

        groundnuts_kg = sacks * kg_per_sack
        revenue = sacks * rate_per_sack
        m1, m2, m3 = st.columns(3)
        m1.metric("Groundnuts Processed", f"{groundnuts_kg:,.1f} kg")
        m2.metric("Estimated Revenue", f"TZS {revenue:,.0f}")

        payment_status = st.selectbox("Payment status", ["Pending", "Partially Paid", "Paid", "Credit"], key="record_payment")
        amount_paid = st.number_input("Amount paid (TZS)", 0.0, 100000000.0, 0.0, key="record_paid")
        machine_problem = st.text_area("Operator observation or machine problem", key="record_problem")
        record_operator = st.selectbox("Machine operator", MACHINE_OPERATORS, key="record_operator")

        if st.button("Save Work Record", type="primary", use_container_width=True):
            if not record_farmer.strip():
                st.warning("Enter the farmer or customer name.")
            else:
                balance = max(revenue - amount_paid, 0.0)
                st.session_state["operator_records"].append({
                    "Date": str(service_date),
                    "Machine": record_machine,
                    "Farmer": record_farmer.strip(),
                    "Village": record_village.strip(),
                    "Sacks": int(sacks),
                    "Kg per Sack": kg_per_sack,
                    "Groundnuts kg": groundnuts_kg,
                    "Start Time": str(start_hour),
                    "End Time": str(end_hour),
                    "Rate per Sack": rate_per_sack,
                    "Revenue TZS": revenue,
                    "Amount Paid TZS": amount_paid,
                    "Balance TZS": balance,
                    "Payment Status": payment_status,
                    "Operator": record_operator,
                    "Operator Observation": machine_problem.strip(),
                })
                save_csv_records(OPERATOR_RECORDS_PATH, st.session_state["operator_records"])
                st.success(f"Recorded {int(sacks)} sacks for {record_farmer.strip()} — TZS {revenue:,.0f}.")

    with history_tab:
        st.markdown('<div class="section-title">Assignments</div>', unsafe_allow_html=True)
        if st.session_state["machine_assignments"]:
            assignments_df = pd.DataFrame(st.session_state["machine_assignments"])
            st.dataframe(assignments_df, use_container_width=True, hide_index=True)
            st.download_button("Download assignments", assignments_df.to_csv(index=False).encode("utf-8"), "machine_assignments.csv", "text/csv")
        else:
            st.info("No machine assignments have been saved yet.")

        st.markdown('<div class="section-title">Processing and Revenue Records</div>', unsafe_allow_html=True)
        if st.session_state["operator_records"]:
            records_df = pd.DataFrame(st.session_state["operator_records"])

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Sacks", f'{int(records_df["Sacks"].sum()):,}')
            c2.metric("Groundnuts", f'{records_df["Groundnuts kg"].sum():,.1f} kg')
            c3.metric("Total Revenue", f'TZS {records_df["Revenue TZS"].sum():,.0f}')
            c4.metric("Outstanding", f'TZS {records_df["Balance TZS"].sum():,.0f}')

            st.dataframe(records_df, use_container_width=True, hide_index=True)
            st.download_button("Download operator records", records_df.to_csv(index=False).encode("utf-8"), "operator_records.csv", "text/csv")

            if st.button("Clear Operator Records", type="secondary"):
                st.session_state["operator_records"] = []
                save_csv_records(OPERATOR_RECORDS_PATH, [])
                st.rerun()
        else:
            st.info("No processing or revenue records have been saved yet.")

if "machine_assignments" not in st.session_state:
    st.session_state["machine_assignments"] = []
if "operator_records" not in st.session_state:
    st.session_state["operator_records"] = []
