import os
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Accident Severity Predictor", page_icon="🚗", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
.hero {
    background: linear-gradient(120deg, #0f2027, #203a43, #2c5364);
    padding: 2rem 2.2rem; border-radius: 18px; margin-bottom: 1.2rem;
    border: 1px solid rgba(255,255,255,0.1);
}
.hero h1 { color: #fff; margin: 0; font-size: 2.3rem; }
.hero p  { color: #b8d4e3; margin: 0.4rem 0 0 0; font-size: 1.05rem; }

.stat {
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
    border-radius: 14px; padding: 1rem; text-align: center;
}
.stat .num { font-size: 1.6rem; font-weight: 700; color: #4fc3f7; }
.stat .lbl { font-size: 0.85rem; color: #9fb3c0; }

.result {
    border-radius: 18px; padding: 1.6rem; text-align: center; color: #fff;
    margin: 0.5rem 0 1rem 0; box-shadow: 0 8px 30px rgba(0,0,0,0.35);
}
.result .big { font-size: 2.4rem; font-weight: 800; }
.result .sub { opacity: 0.9; }

.bar-wrap { margin: 0.6rem 0; }
.bar-label { display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 4px; }
.bar-bg { background: rgba(255,255,255,0.1); border-radius: 10px; height: 16px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 10px; transition: width 1s ease; }

.meter-bg { background: linear-gradient(90deg, #22c55e, #f59e0b, #ef4444);
            height: 18px; border-radius: 10px; position: relative; margin-top: 8px; }
.meter-pin { position: absolute; top: -6px; width: 6px; height: 30px; background: #fff;
             border-radius: 3px; box-shadow: 0 0 8px #000; }

div.stButton > button {
    width: 100%; background: linear-gradient(90deg, #ff512f, #dd2476);
    color: white; font-weight: 700; font-size: 1.1rem; border: none;
    padding: 0.7rem; border-radius: 12px;
}
div.stButton > button:hover { transform: scale(1.02); color: white; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    return joblib.load("best_model.pkl"), joblib.load("model_meta.pkl")


model, meta = load()
opts = meta["options"]

COLORS = {
    "Slight": ("linear-gradient(135deg,#11998e,#38ef7d)", "#22c55e", "🟢"),
    "Serious": ("linear-gradient(135deg,#f7971e,#ffd200)", "#f59e0b", "🟠"),
    "Fatal": ("linear-gradient(135deg,#cb2d3e,#ef473a)", "#ef4444", "🔴"),
}

# ---------- Hero ----------
st.markdown("""
<div class="hero">
  <h1>🚗 Traffic Accident Severity Predictor</h1>
  <p>Use machine learning to understand how severe an accident could be under different conditions.</p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
for col, num, lbl in zip(
    [c1, c2, c3, c4],
    ["20,100", "3", "15", "Gradient Boosting"],
    ["Accidents analysed", "Severity classes", "Data columns", "Final model"],
):
    col.markdown(f'<div class="stat"><div class="num">{num}</div><div class="lbl">{lbl}</div></div>',
                 unsafe_allow_html=True)
st.write("")

# ---------- Sidebar inputs ----------
with st.sidebar:
    st.header("⚙️Choose Conditions")
    city = st.selectbox("📍 City", sorted(meta["city_coords"].keys()))
    weather = st.selectbox("🌦️ Weather", opts["Weather"])
    road_cond = st.selectbox("🛣️ Road condition", opts["Road_Condition"])
    road_type = st.selectbox("🛤️ Road type", opts["Road_Type"])
    light = st.selectbox("💡 Light condition", opts["Light_Condition"])
    vehicle = st.selectbox("🏍️ Vehicle type", opts["Vehicle_Type"])
    speed = st.select_slider("⚡ Speed limit", options=meta["speed_limits"])
    num_veh = st.number_input("🚙 Number of vehicles", 1, 10, 2)
    age = st.slider("🧑 Driver age", 16, 90, 30)
    hour = st.slider("🕐 Hour of day", 0, 23, 12)
    weekday = st.selectbox(
        "📅 Day of week", range(7),
        format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d])
    month = st.selectbox("🗓️ Month", range(1, 13), index=5)
    go = st.button("🔮 Predict severity")

# ---------- Tabs ----------
tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Insights", "ℹ️ About"])

with tab1:
    if not go:
        st.info("👈 Choose conditions in the sidebar and click **Predict severity**.")
    else:
        coords = meta["city_coords"][city]
        row = pd.DataFrame([{
            "City": city,
            "Latitude": coords["Latitude"], "Longitude": coords["Longitude"],
            "Weather": weather, "Road_Condition": road_cond, "Road_Type": road_type,
            "Light_Condition": light, "Vehicle_Type": vehicle,
            "Speed_Limit": speed, "Num_Vehicles": num_veh, "Driver_Age": age,
            "Month": month, "Weekday": weekday, "Hour": hour,
        }])
        row = pd.get_dummies(row).reindex(columns=meta["columns"], fill_value=0)

        probs = model.predict_proba(row)[0]
        result = pd.Series(probs, index=model.classes_)
        top = result.idxmax()
        grad, solid, emoji = COLORS.get(top, COLORS["Slight"])

        left, right = st.columns([1, 1])
        with left:
            st.markdown(f"""
            <div class="result" style="background:{grad}">
              <div class="sub">Predicted severity</div>
              <div class="big">{emoji} {top}</div>
              <div class="sub">Confidence: {result[top]*100:.1f}%</div>
            </div>""", unsafe_allow_html=True)

            # risk meter: Serious aadha, Fatal poora weight
            risk = (0.5 * result.get("Serious", 0) + 1.0 * result.get("Fatal", 0)) * 100
            risk = max(2, min(98, risk))
            st.markdown(f"**Risk meter: {risk:.0f}/100**")
            st.markdown(f'<div class="meter-bg"><div class="meter-pin" style="left:{risk}%"></div></div>',
                        unsafe_allow_html=True)

        with right:
            st.markdown("#### Probability breakdown")
            for label in ["Fatal", "Serious", "Slight"]:
                if label in result.index:
                    p = result[label] * 100
                    _, c, e = COLORS[label]
                    st.markdown(f"""
                    <div class="bar-wrap">
                      <div class="bar-label"><span>{e} {label}</span><span>{p:.1f}%</span></div>
                      <div class="bar-bg"><div class="bar-fill" style="width:{p}%; background:{c}"></div></div>
                    </div>""", unsafe_allow_html=True)

        st.markdown("#### 📍 Selected city")
        st.map(pd.DataFrame({"lat": [coords["Latitude"]], "lon": [coords["Longitude"]]}), zoom=9)

        tips = []
        if speed >= 70:
            tips.append("Zyada speed limit wale road par severity badhti hai.")
        if weather in ["Fog", "Rain", "Snow"]:
            tips.append(f"{weather} mein visibility aur grip kam hoti hai.")
        if hour >= 20 or hour <= 5:
            tips.append("Raat ke waqt accident zyada gambhir ho sakte hain.")
        if "Motorcycle" in vehicle:
            tips.append("Motorcycle sawaron ko zyada chot lagne ka khatra hota hai.")
        if tips:
            st.warning("**Risk factors:**\n\n" + "\n".join(f"- {t}" for t in tips))

with tab2:
    st.subheader("Insights of model and data")
    a, b = st.columns(2)
    if os.path.exists("weather_severity.png"):
        a.image("weather_severity.png", caption="Weather ke hisaab se severity (%)")
    if os.path.exists("confusion_matrix.png"):
        b.image("confusion_matrix.png", caption="Gradient Boosting confusion matrix")
    st.markdown("""
| Metric | Random Forest | Gradient Boosting |
|---|---|---|
| Accuracy | 0.72 | 0.71 |
| Fatal recall | 0.43 | **0.70** |
| Fatal F1 | 0.46 | **0.54** |
| Macro avg F1 | 0.61 | **0.63** |
""")

with tab3:
    st.subheader("About this project")

    st.markdown("""
### 🎯 What is this?
**Traffic Accident Severity Predictor** is a machine learning app that estimates how severe a road accident could be (**Slight, Serious or Fatal**) based on the conditions around it: weather, road type, lighting, vehicle, speed limit, driver age and time of day.

### 💡 Why it matters
Road accidents are a major public safety problem. By learning from past accident records, this project helps show **which conditions make accidents more dangerous**, so that high-risk situations can be recognised and better prepared for.

### 🧠 How it works
1. **Data:** 20,100 accident records with 15 attributes (location, weather, road, vehicle, driver and time).
2. **Preparation:** Missing values were filled, and Month, Weekday and Hour were extracted from the date and time.
3. **Imbalance handling:** Only about 8% of accidents are Fatal, so the model uses balanced class weights to avoid ignoring the rare but most serious cases.
4. **Models compared:** Random Forest and Gradient Boosting. **Gradient Boosting** was chosen as the final model because it detects far more fatal accidents (recall 0.43 → 0.70).
5. **Prediction:** The app returns the probability of each severity class, plus a simple risk meter.

### 🔍 Key findings
- **Speed limit** is the strongest predictor of severity.
- **Location, driver age and time of day** also play a major role.
- **Rain, fog and snow** increase the share of Serious and Fatal accidents compared with clear weather.

### ⚠️ Limitations
- The dataset has about 20,000 records, so predictions are estimates, not guarantees.
- Factors such as impact speed, seatbelt use and vehicle condition are not in the data.
- Fatal precision is about 0.44, so some Fatal predictions are false alarms. The model is tuned to catch more real fatal cases instead.
- This is a student project and **must not be used for real safety or legal decisions**.

### 🛠️ Built with
Python · Pandas · Scikit-learn · Matplotlib · Seaborn · Streamlit

### 🚀 Future improvements
More data, additional features (such as vehicle speed and road traffic density), hyperparameter tuning, and real-time weather integration.

---
*Developed by: Shreya Jaiswal*
""")