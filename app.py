import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json

# --- Load assets ---
@st.cache_resource
def load_assets():
    with open('fraud_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('amount_scaler.pkl', 'rb') as f:
        amount_scaler = pickle.load(f)
    with open('time_scaler.pkl', 'rb') as f:
        time_scaler = pickle.load(f)
    return model, amount_scaler, time_scaler

with open('fraud_columns.json') as f:
    feature_cols = json.load(f)
with open('fraud_metrics.json') as f:
    metrics = json.load(f)
with open('v_stats.json') as f:
    v_stats = json.load(f)

model, amount_scaler, time_scaler = load_assets()

# --- Precompute profiles ---
profiles = {
    'normal': {f'V{i}': v_stats[f'V{i}']['mean'] for i in range(1, 29)},
    'fraud':  {f'V{i}': v_stats[f'V{i}']['fraud_mean'] for i in range(1, 29)},
    'borderline': {f'V{i}': (v_stats[f'V{i}']['mean'] +
                              v_stats[f'V{i}']['fraud_mean']) / 2
                   for i in range(1, 29)}
}

# --- Page config ---
st.set_page_config(page_title="Fraud Detection", page_icon="🔐", layout="wide")
st.title("🔐 Credit Card Fraud Detector")
st.markdown("Detect fraudulent transactions using Random Forest trained with SMOTE oversampling.")
st.divider()

tab1, tab2, tab3 = st.tabs(["🔍 Analyze Transaction",
                             "📊 Model Comparison", "📚 How It Works"])

# ---- TAB 1: Predict ----
with tab1:
    st.subheader("Enter Transaction Details")

    # --- Profile selector FIRST so it affects everything below ---
    st.markdown("**Quick Profiles — select one then click Analyze:**")
    p1, p2, p3, _ = st.columns([1, 1, 1, 2])

    if p1.button("🟢 Normal Purchase", use_container_width=True):
        st.session_state['profile'] = 'normal'
    if p2.button("🔴 Likely Fraud", use_container_width=True):
        st.session_state['profile'] = 'fraud'
    if p3.button("🟡 Borderline", use_container_width=True):
        st.session_state['profile'] = 'borderline'

    # Get active profile
    profile_key = st.session_state.get('profile', 'normal')
    active_profile = profiles[profile_key]

    # Show which profile is active
    profile_labels = {
        'normal': '🟢 Normal Purchase',
        'fraud': '🔴 Likely Fraud',
        'borderline': '🟡 Borderline'
    }
    st.info(f"Active profile: **{profile_labels[profile_key]}**")

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Transaction Info**")
        amount = st.number_input("Transaction Amount (€)",
                                  min_value=0.0, max_value=30000.0,
                                  value=1.0 if profile_key == 'fraud' else 50.0)
        time_hrs = st.slider("Time of Day (hours)",
                              0, 47,
                              2 if profile_key == 'fraud' else 12)

    with col2:
        st.markdown("**Key V Feature Values (from profile)**")
        st.caption("V1-V28 are anonymized PCA features set automatically by profile.")
        key_features = ['V17', 'V14', 'V12', 'V10', 'V11', 'V4']
        for feat in key_features:
            val = active_profile[feat]
            color = "🔴" if val < -3 else "🟢"
            st.text(f"{color} {feat}: {val:.3f}")

    st.divider()

    if st.button("🔍 Analyze Transaction", use_container_width=True, type="primary"):

        # Use profile V values directly
        v_values = active_profile

        # Scale amount and time
        amount_sc = float(amount_scaler.transform([[amount]])[0][0])
        time_sc   = float(time_scaler.transform([[time_hrs * 3600]])[0][0])

        # Build input dataframe
        input_data = {col: 0.0 for col in feature_cols}
        for feat, val in v_values.items():
            if feat in input_data:
                input_data[feat] = val
        input_data['Amount_scaled'] = amount_sc
        input_data['Time_scaled']   = time_sc

        input_df = pd.DataFrame([input_data])[feature_cols]

        # Predict
        fraud_prob = model.predict_proba(input_df)[0][1]
        prediction = model.predict(input_df)[0]

        # --- Results ---
        st.subheader("🔐 Risk Assessment")
        r1, r2, r3 = st.columns(3)

        if prediction == 1:
            r1.error("### 🚨 FRAUD DETECTED")
        else:
            r1.success("### ✅ LEGITIMATE")

        r2.metric("Fraud Probability", f"{fraud_prob*100:.1f}%")
        r3.metric("Amount", f"€{amount:,.2f}")

        # Risk gauge
        st.markdown("**Risk Level:**")
        st.progress(float(fraud_prob))
        risk_level = "🔴 High Risk"   if fraud_prob > 0.7 else \
                     "🟡 Medium Risk" if fraud_prob > 0.3 else \
                     "🟢 Low Risk"
        st.caption(f"Risk level: **{risk_level}** | "
                   f"Profile: **{profile_labels[profile_key]}**")

        # Risk signals
        st.subheader("⚠️ Risk Signals")
        sig1, sig2 = st.columns(2)
        signals = {
            "Late night transaction (0-6hrs)":  time_hrs < 6,
            "High amount (>€500)":              amount > 500,
            "Very low amount (<€1, test txn)":  amount < 1,
            "V17 in fraud range (<-5)":         v_values.get('V17', 0) < -5,
            "V14 in fraud range (<-5)":         v_values.get('V14', 0) < -5,
            "V12 in fraud range (<-3)":         v_values.get('V12', 0) < -3,
        }
        for i, (signal, triggered) in enumerate(signals.items()):
            col = sig1 if i % 2 == 0 else sig2
            if triggered:
                col.warning(f"⚠️ {signal}")
            else:
                col.success(f"✅ OK: {signal}")

        # Business recommendation
        st.subheader("💡 Recommended Action")
        if fraud_prob > 0.7:
            st.error("🚨 **Block transaction immediately.** "
                     "Alert cardholder and request verification.")
        elif fraud_prob > 0.3:
            st.warning("⚠️ **Flag for review.** "
                       "Send OTP verification to cardholder before processing.")
        else:
            st.success("✅ **Approve transaction.** Low fraud risk detected.")

# ---- TAB 2: Model Comparison ----
with tab2:
    st.subheader("Model Performance — Test Set (56,962 transactions, 75 fraud)")

    met_df = pd.DataFrame(metrics).T[
        ['Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC']]
    st.dataframe(met_df.style.highlight_max(axis=0, color='#d4edda'),
                 use_container_width=True)

    st.divider()
    st.subheader("Business Tradeoff Analysis")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Confusion Matrix Summary**")
        cm_data = pd.DataFrame({
            'Model':             ['Logistic Regression',
                                  'Random Forest', 'Gradient Boosting'],
            'Fraud Caught (TP)': [61, 55, 57],
            'Missed Fraud (FN)': [14, 20, 18],
            'False Alarms (FP)': [66,  2, 39],
        })
        st.dataframe(cm_data.set_index('Model'), use_container_width=True)

    with col_b:
        st.markdown("**Which model to choose?**")
        st.markdown("""
        - 🏦 **Bank priority = catch fraud** → Logistic Regression
          (highest recall 0.81, catches 61/75 frauds)
        - 👤 **Customer priority = no false blocks** → Random Forest
          (only 2 false alarms, 96% precision)
        - ⚖️ **Balanced** → Gradient Boosting

        **Production choice**: Random Forest — 96% precision means
        almost every fraud alert is real, reducing investigation costs.
        """)

    st.divider()
    st.subheader("Why PR-AUC, not ROC-AUC?")
    st.markdown("""
    All three models have ROC-AUC > 0.97 — looks great. But ROC uses True Negative
    Rate which is always high when you have 56,887 legitimate transactions.
    Even a mediocre model looks good on ROC with extreme imbalance.

    **PR-AUC only looks at the minority class** — how well you find the 75 fraud cases.
    Random Forest PR-AUC of 0.815 means it's **815x better than random** at finding fraud.
    The baseline PR-AUC for random guessing is 0.001 (0.1% fraud rate).
    """)

# ---- TAB 3: How It Works ----
with tab3:
    st.subheader("The Class Imbalance Problem")
    st.markdown("""
    ### The Data
    - **284,807 transactions** over 48 hours of real European card data
    - Only **492 are fraud** — just 0.17%
    - A model predicting "not fraud" always scores **99.83% accuracy** but catches **zero fraud**

    ### Why Standard ML Fails
    The model sees 545 legitimate transactions for every 1 fraud case.
    It learns: *"Just predict legitimate — I am almost always right."*
    It never learns what fraud actually looks like.

    ### SMOTE — The Fix
    SMOTE creates **synthetic fraud examples** by interpolating between real ones:
    - Real fraud A:  [V1=−3.2, V14=−8.1, Amount=9.99]
    - Real fraud B:  [V1=−4.1, V14=−9.3, Amount=15.50]
    - SMOTE creates: [V1=−3.6, V14=−8.7, Amount=12.25]

    After SMOTE: **22,742 fraud examples** (up from 417), ratio 10:1 instead of 545:1.

    ### Key Rule: SMOTE on Training Data Only
    Test data must reflect the real world distribution (0.17% fraud).
    Applying SMOTE to test data would give falsely optimistic results.

    ### Why PR-AUC over ROC-AUC
    PR-AUC only measures minority class performance — the honest metric.
    Baseline PR-AUC = 0.001. Our best model = 0.815. **815x better than random.**
    """)