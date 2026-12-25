import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

st.set_page_config(page_title="FraudWatch", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #0b1120; color: #f1f5f9; }
[data-testid="stMetric"] {
    background: #172238;
    padding: 18px;
    border-radius: 12px;
}
section[data-testid="stSidebar"] { background: #111c30; }
</style>
""", unsafe_allow_html=True)


# Sample data (fake, for demonstration)
@st.cache_data
def generate_data(n=1000):
    rng = np.random.default_rng(42)

    amount = rng.lognormal(10.5, 1.3, n)
    hour = rng.integers(0, 24, n)
    distance = rng.exponential(40, n)
    previous = rng.poisson(2, n)

    score = (
        (amount > 200000).astype(int) * 2
        + (hour < 5).astype(int)
        + (distance > 100).astype(int) * 2
        + (previous > 5).astype(int)
    )

    probability = 1 / (1 + np.exp(-(score - 3)))
    fraud = rng.binomial(1, probability)

    return pd.DataFrame({
        "transaction_id": [f"TX{i:05d}" for i in range(n)],
        "amount": amount.round(2),
        "hour": hour,
        "distance_km": distance.round(2),
        "previous_transactions": previous,
        "is_fraud": fraud
    })


# Risk engine
def analyse_transaction(df):
    df = df.copy()

    df["risk_score"] = (
        (df["amount"] > 200000).astype(int) * 30
        + (df["hour"] < 5).astype(int) * 20
        + (df["distance_km"] > 100).astype(int) * 30
        + (df["previous_transactions"] > 5).astype(int) * 20
    )

    df["risk_score"] = df["risk_score"].clip(0, 100)

    df["risk_level"] = pd.cut(
        df["risk_score"],
        bins=[-1, 29, 59, 100],
        labels=["Low", "Medium", "High"]
    )

    return df


# Sidebar
st.sidebar.title("🛡️ FraudWatch")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Transaction Analyzer", "Dataset Upload",
     "Machine Learning", "About"]
)

st.sidebar.caption("FraudWatch v1.0 | Educational analytics")

sample_data = generate_data()

if page == "Dashboard":
    st.title("🛡️ FraudWatch Dashboard")
    st.caption("Transaction risk monitoring (synthetic data)")

    data = analyse_transaction(sample_data)

    total = len(data)
    flagged = (data["risk_level"] == "High").sum()
    rate = flagged / total * 100
    average = data["amount"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions", f"{total:,}")
    c2.metric("High Risk", f"{flagged:,}")
    c3.metric("High-Risk Rate", f"{rate:.2f}%")
    c4.metric("Average Amount", f"₦{average:,.0f}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Risk Distribution")
        risk_counts = data["risk_level"].value_counts().reset_index()
        risk_counts.columns = ["Risk", "Count"]
        fig = px.pie(risk_counts, names="Risk", values="Count", hole=0.5)
        st.plotly_chart(fig)

    with right:
        st.subheader("Transaction Amounts")
        fig = px.histogram(data, x="amount", nbins=30)
        st.plotly_chart(fig)

    st.subheader("Highest-Risk Transactions")
    st.dataframe(data.sort_values("risk_score", ascending=False).head(15))

elif page == "Transaction Analyzer":
    st.title("Transaction Analyzer")
    st.write("Enter fictional transaction details for a risk assessment.")

    with st.form("transaction_form"):
        amount = st.number_input(
            "Transaction amount (₦)", min_value=0.0, value=5000.0
        )
        hour = st.slider("Transaction hour", 0, 23, 12)
        distance = st.number_input(
            "Distance from usual location (km)", min_value=0.0, value=5.0
        )
        previous = st.number_input(
            "Previous transactions", min_value=0, value=2
        )
        submitted = st.form_submit_button("Analyse Transaction")

    if submitted:
        transaction = pd.DataFrame([{
            "amount": amount,
            "hour": hour,
            "distance_km": distance,
            "previous_transactions": previous
        }])

        result = analyse_transaction(transaction).iloc[0]

        st.subheader("Analysis Result")
        st.metric("Risk Score", f"{result['risk_score']}/100")
        st.write(f"Risk classification: **{result['risk_level']}**")

        if result["risk_level"] == "High":
            st.warning("Elevated risk signals. Further review recommended.")
        elif result["risk_level"] == "Medium":
            st.info("Some risk signals. Review may be appropriate.")
        else:
            st.success("Few risk signals under the current rules.")

        st.caption("This is a rule-based estimate, not proof of fraud.")

elif page == "Dataset Upload":
    st.title("Dataset Upload")
    st.write(
        "Upload a CSV with these columns: amount, hour, "
        "distance_km, previous_transactions"
    )

    uploaded = st.file_uploader("Choose CSV file", type=["csv"])

    if uploaded:
        try:
            df = pd.read_csv(uploaded)

            required = [
                "amount", "hour", "distance_km", "previous_transactions"
            ]
            missing = [col for col in required if col not in df.columns]

            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            elif df.empty:
                st.error("The dataset is empty.")
            else:
                df[required] = df[required].apply(
                    pd.to_numeric, errors="raise"
                )

                if (
                    not np.isfinite(df[required].to_numpy()).all()
                    or (df[required] < 0).any().any()
                    or (df["hour"] > 23).any()
                    or (df["hour"] % 1 != 0).any()
                ):
                    st.error("The dataset contains invalid values.")
                else:
                    result = analyse_transaction(df)
                    st.success("Dataset analysed successfully.")
                    st.metric("Records", len(result))
                    st.dataframe(result)
                    st.download_button(
                        "Download Analysis",
                        result.to_csv(index=False),
                        "fraudwatch_analysis.csv",
                        "text/csv"
                    )

        except Exception:
            st.error("Unable to process this CSV. Check its format.")

elif page == "Machine Learning":
    st.title("Machine Learning Lab")
    st.write("Train a demonstration model using synthetic data.")

    if st.button("Train Demonstration Model"):
        data = generate_data(5000)

        features = [
            "amount", "hour", "distance_km", "previous_transactions"
        ]
        X = data[features]
        y = data["is_fraud"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            class_weight="balanced",
            random_state=42
        )
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        st.success("Model training completed.")
        st.subheader("Model Evaluation")
        st.text(classification_report(y_test, predictions, zero_division=0))
        st.write("ROC AUC:", round(roc_auc_score(y_test, probabilities), 3))

        importance = pd.DataFrame({
            "Feature": features,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False)

        fig = px.bar(
            importance, x="Importance", y="Feature",
            orientation="h", title="Feature Importance"
        )
        st.plotly_chart(fig)

        st.warning(
            "These results come from synthetic data. They do not "
            "show real-world fraud detection ability."
        )

elif page == "About":
    st.title("About FraudWatch")
    st.markdown("""
FraudWatch is an educational transaction risk analytics project.

- Analyse transaction data
- Spot unusual patterns
- Explore machine learning
- Visualise risk statistics

**Version:** 1.0

**Disclaimer:** This is a prototype. It does not verify
transactions or prove that fraud has happened.
""")
