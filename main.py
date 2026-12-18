"""Streamlit web app for Weather-Related Disease Prediction."""

from __future__ import annotations

import streamlit as st

from src.predict import load_bundle, predict_disease

st.set_page_config(
    page_title="Weather-Related Disease Predictor",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading disease prediction model...")
def get_bundle() -> dict:
    return load_bundle()


def _format_symptom(name: str) -> str:
    return name.replace("_", " ").title()


def main() -> None:
    try:
        bundle = get_bundle()
    except Exception as exc:
        st.error(f"Failed to load model bundle: {exc}")
        st.stop()

    symptom_cols: list[str] = bundle["symptom_columns"]
    metrics = bundle.get("metrics")

    # Sidebar
    with st.sidebar:
        st.header("Model Info")
        if metrics:
            t = metrics["test"]
            m1, m2 = st.columns(2)
            m1.metric("Test Accuracy", f"{t['accuracy'] * 100:.1f}%")
            m2.metric("Macro ROC-AUC", f"{t['roc_auc_ovr_macro']:.3f}")
            cv = metrics["cv_5fold"]
            st.caption(
                f"5-fold CV Accuracy: **{cv['accuracy_mean'] * 100:.1f}% ± {cv['accuracy_std'] * 100:.1f}%**"
            )
            st.caption(
                f"**{metrics['num_classes']} diseases** · **{metrics['num_features']} active features**"
            )
        st.divider()
        st.caption("Built with scikit-learn, pandas, and Streamlit.")

    st.title("Weather-Related Disease Predictor")
    st.warning(
        "**Medical Disclaimer:** This app is for educational and portfolio demonstration only. "
        "It is **not** a medical diagnosis tool — always consult a qualified healthcare professional."
    )

    col_left, col_right = st.columns([1.45, 1.0], gap="large")

    with col_left:
        with st.form("disease_form"):
            st.subheader("Patient & Weather Inputs")
            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("Age", min_value=1, max_value=100, value=35)
                gender = st.radio("Gender", options=["Male", "Female"], horizontal=True)
                temperature = st.slider(
                    "Temperature (°C)",
                    min_value=-15.0,
                    max_value=45.0,
                    value=25.0,
                    step=0.5,
                )
            with c2:
                # Dataset stores Humidity as 0.0-1.0 fraction; UI displays % for clarity.
                humidity_pct = st.slider(
                    "Humidity (%)",
                    min_value=0,
                    max_value=100,
                    value=75,
                    help="Converted automatically to a 0.0–1.0 fraction to match the training dataset.",
                )
                wind_speed = st.slider(
                    "Wind Speed (km/h)",
                    min_value=0.0,
                    max_value=35.0,
                    value=10.0,
                    step=0.5,
                )

            st.subheader("Symptoms")
            st.caption("Select any symptoms the patient is currently experiencing.")
            symptom_values: dict[str, int] = {}
            sym_cols = st.columns(3)
            for idx, sym in enumerate(symptom_cols):
                with sym_cols[idx % 3]:
                    symptom_values[sym] = int(st.checkbox(_format_symptom(sym), key=f"sym_{sym}"))

            submitted = st.form_submit_button("Predict Disease", type="primary", use_container_width=True)

        if submitted:
            record = {
                "Age": float(age),
                "Gender": 1.0 if gender == "Male" else 0.0,
                "Temperature (C)": float(temperature),
                "Humidity": float(humidity_pct) / 100.0,
                "Wind Speed (km/h)": float(wind_speed),
                **{k: float(v) for k, v in symptom_values.items()},
            }
            try:
                st.session_state["last_prediction"] = predict_disease(record, bundle, top_k=3)
                st.session_state["selected_symptom_count"] = sum(symptom_values.values())
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    with col_right:
        st.subheader("Prediction Result")
        res = st.session_state.get("last_prediction")
        if res is None:
            st.info("Adjust patient/weather inputs, check symptoms, and click **Predict Disease**.")
        else:
            st.success(f"**Top Prediction:** {res['disease']}")
            st.metric("Model Confidence", f"{res['confidence']:.1f}%")
            st.progress(min(max(res["confidence"] / 100.0, 0.0), 1.0))

            st.markdown("#### Top 3 Possibilities")
            for item in res["top_predictions"]:
                st.markdown(f"- **{item['disease']}** — `{item['probability']:.1f}%`")

            sym_count = st.session_state.get("selected_symptom_count", 0)
            st.caption(f"Symptoms selected: **{sym_count}**")


if __name__ == "__main__":
    main()
