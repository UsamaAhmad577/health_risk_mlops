import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import time # Used to simulate a network delay when fetching data

st.set_page_config(layout="wide")

# --- MOCK DATA GENERATION (Simulating a LIVE API) ---

# Mock the list of users available in the system
USER_IDS = [1001, 1002, 1003, 1004, 1005]

@st.cache_data
def load_authorities_data():
    """Loads static/slowly changing data for the authorities dashboard."""
    
    # Mock Risk Map Data (e.g., district-level predictions)
    risk_map_data = pd.DataFrame({
        'District': ['Alpha', 'Beta', 'Gamma', 'Delta', 'Epsilon'],
        'Latitude': [30.28, 30.55, 30.82, 31.10, 30.60],
        'Longitude': [-97.74, -97.52, -97.35, -97.18, -97.45],
        'Risk_Value': np.random.uniform(0.1, 0.9, 5),
    })
    risk_map_data['Risk_Level'] = pd.cut(risk_map_data['Risk_Value'], 
                                         bins=[0, 0.33, 0.66, 1], 
                                         labels=['Low', 'Moderate', 'High'])

    # Mock Model Metrics Data (e.g., from MLflow or monitoring system)
    date_range = pd.to_datetime(pd.date_range(start='2025-11-01', periods=30, freq='D'))
    model_metrics = pd.DataFrame({
        'Date': date_range,
        'Accuracy': np.clip(np.random.normal(0.90, 0.02, 30), 0.85, 0.95),
        'Drift_PSI': np.clip(np.random.normal(0.15, 0.05, 30), 0.05, 0.35)
    })
    
    return risk_map_data, model_metrics

def fetch_personal_risk(user_id):
    """
    Simulates calling a LIVE MODEL API endpoint for a specific user.
    The data changes dynamically based on the user_id.
    """
    time.sleep(0.5) # Simulate API latency

    np.random.seed(user_id) # Seed the random generator to make data consistent for the same user

    # Generate current personalized risk score
    current_score = np.random.uniform(0.1, 0.9)
    
    # Generate risk trend over the last 7 days
    risk_history = np.clip(np.random.normal(current_score, 0.05, 7), 0.1, 0.9)
    risk_history_df = pd.DataFrame({
        'Day': pd.date_range(end=pd.Timestamp.now(), periods=7, freq='D'),
        'Score': risk_history
    })
    
    # Determine trend and comparison
    start_score = risk_history_df['Score'].iloc[0]
    end_score = risk_history_df['Score'].iloc[-1]
    trend = "increasing" if end_score > start_score else "decreasing"
    
    # Mock area risk
    area_risk = np.random.uniform(0.4, 0.6)

    return {
        'score': current_score,
        'trend_status': trend,
        'area_risk': area_risk,
        'history': risk_history_df
    }

# --- Initialize Data and Session State ---
risk_data, metrics_data = load_authorities_data()

# Initialize session state for the selected user
if 'selected_user' not in st.session_state:
    st.session_state['selected_user'] = USER_IDS[0]

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("Dashboard Views")
view = st.sidebar.radio("Select Audience:", ["Health Authorities", "Citizens"])

# ----------------------------------------------------------------------
# DASHBOARD 1: Health Authorities (Strategic & MLOps)
# ----------------------------------------------------------------------

if view == "Health Authorities":
    st.title("🏥 Public Health Risk Oversight")
    st.markdown("Real-time risk maps, predictive alerts, and model performance monitoring.")
    
    # A. RISK MAP (CORE)
    st.header("1. Geographical Risk Hotspots")
    col1, col2 = st.columns([3, 1])

    with col1:
        # Plotly Map for Choropleth visualization
        risk_map = px.scatter_mapbox(risk_data, lat="Latitude", lon="Longitude", color="Risk_Level", size="Risk_Value",
                                    color_discrete_map={'High': 'red', 'Moderate': 'orange', 'Low': 'green'},
                                    zoom=8, height=400, hover_data=['District', 'Risk_Value'])
        risk_map.update_layout(mapbox_style="open-street-map")
        st.plotly_chart(risk_map, use_container_width=True)
        # 

    with col2:
        # B. PREDICTIVE ALERTS
        st.subheader("🚨 Critical Alerts")
        high_risk = risk_data[risk_data['Risk_Level'] == 'High'].sort_values('Risk_Value', ascending=False)
        if not high_risk.empty:
            for _, row in high_risk.head(3).iterrows():
                st.warning(f"**{row['District']}** | Risk: {row['Risk_Value']:.2f}", icon="⚠️")
        else:
            st.success("No immediate critical risk alerts detected.")

    # C. MODEL HEALTH (MLOPS)
    st.header("2. MLOps Model Performance & Drift")
    col3, col4, col5 = st.columns(3)

    latest_metrics = metrics_data.iloc[-1]
    
    with col3:
        # Display latest training accuracy
        st.metric(label="Latest Model Accuracy", value=f"{latest_metrics['Accuracy']*100:.2f}%", 
                  delta=f"{latest_metrics['Accuracy'] - metrics_data.iloc[-2]['Accuracy']:.3f}")
    
    with col4:
        # D. DATA DRIFT ALERT
        drift_status = "High" if latest_metrics['Drift_PSI'] > 0.25 else "Low"
        st.metric(label="Data Drift (PSI)", value=f"{latest_metrics['Drift_PSI']:.2f}", 
                  delta_color=("inverse" if drift_status == "High" else "normal"),
                  delta=drift_status)
    
    with col5:
        # E. PIPELINE STATUS
        st.metric(label="CI/CD Pipeline Status", value="SUCCESS", delta="Last Run: 2h ago")

    # F. TREND ANALYSIS
    st.subheader("Performance Trend Over Time")
    acc_chart = px.line(metrics_data, x='Date', y='Accuracy', title='Model Accuracy Over Time')
    st.plotly_chart(acc_chart, use_container_width=True)

# ----------------------------------------------------------------------
# DASHBOARD 2: Citizens (Personalized & Dynamic)
# ----------------------------------------------------------------------

elif view == "Citizens":
    st.title("👤 Your Personalized Health Risk Status")
    
    # Sidebar control for user selection
    st.sidebar.subheader("User Selection")
    # This selects the user and updates the session state
    st.session_state['selected_user'] = st.sidebar.selectbox(
        "Select User ID:", USER_IDS, 
        index=USER_IDS.index(st.session_state['selected_user'])
    )

    # --- DYNAMIC DATA FETCH ---
    personal_risk = fetch_personal_risk(st.session_state['selected_user'])
    
    st.markdown("---")
    
    # A. PERSONAL RISK SCORE (CORE)
    col1, col2 = st.columns(2)
    
    current_score = personal_risk['score']
    
    with col1:
        st.header("Your Current Risk Level")
        # Dynamic display based on the live score
        if current_score >= 0.7:
            st.error(f"## HIGH RISK ({current_score:.2f})")
        elif current_score >= 0.4:
            st.warning(f"## MODERATE RISK ({current_score:.2f})")
        else:
            st.success(f"## LOW RISK ({current_score:.2f})")

    with col2:
        # B. LOCAL/GEO-ALERTS & C. RISK TREND METRICS
        st.subheader("Trends & Local Context")
        
        # Trend information
        trend_emoji = "⬆️" if personal_risk['trend_status'] == 'increasing' else "⬇️"
        st.info(f"{trend_emoji} Your risk is **{personal_risk['trend_status']}** compared to the start of the week.")
        
        # Comparison
        area_risk_status = "higher" if current_score > personal_risk['area_risk'] else "lower"
        st.markdown(f"Your personal risk is **{area_risk_status}** than the average risk in your area ({personal_risk['area_risk']:.2f}).")


    # C. RISK TREND PLOT
    st.header("Risk Trend Over 7 Days")
    trend_chart = px.line(personal_risk['history'], x='Day', y='Score', 
                          title='Your Risk Score History', markers=True)
    st.plotly_chart(trend_chart, use_container_width=True)

    st.markdown("---")
    st.header("Recommended Actions")

    # D. EDUCATIONAL GUIDANCE
    if current_score >= 0.5:
        st.write("### **Action Required**")
        st.error("* **Consultation:** Limit exposure to high-risk environments. Consult your healthcare provider for a preventative check-up.")
        st.error("* **Diet:** Review your diet plan with a focus on risk-mitigating foods.")
    else:
        st.write("### **Stay Safe**")
        st.info("* **Maintenance:** Maintain current healthy habits.")
        st.info("* **Information:** Stay informed about local health warnings (e.g., air quality alerts).")