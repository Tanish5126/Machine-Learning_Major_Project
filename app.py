"""Streamlit interface for the academic wheat urea dose estimator."""

import streamlit as st

from utils import INPUT_BOUNDS, estimate_dose, load_artifacts

FIELD_LABELS = {
    "soil_nitrogen": "Available Soil Nitrogen (kg/ha)",
    "organic_carbon": "Soil Organic Carbon (%)",
    "field_area": "Field Area (hectares)",
}


def main():
    st.set_page_config(page_title="Urea Dose Estimator for Wheat Fields", layout="wide")
    st.title("Urea Dose Estimator for Wheat Fields")
    st.write("Estimate stage-specific urea quantities from soil tests and a regression model trained on synthetic data.")
    st.info(
        "Academic demonstration. The synthetic estimates and demonstration upper limit "
        "have no field-trial validation. Verify the suggestion with your local soil testing "
        "laboratory or agricultural expert before actual application."
    )

    try:
        model, metadata = load_artifacts()
    except FileNotFoundError:
        st.error("Model files are missing. Run notebooks/model_selection.ipynb to generate them.")
        return

    limit = metadata["safe_upper_limit_kg_ha"]
    st.caption(f"Demonstration upper limit: {limit:.2f} kg urea/ha per application stage.")

    with st.form("soil_tests"):
        st.subheader("Soil test and field details")
        left, right = st.columns(2)
        with left:
            nitrogen = st.slider(
                FIELD_LABELS["soil_nitrogen"], *INPUT_BOUNDS["soil_nitrogen"],
                value=250, step=1, help="Available nitrogen from your soil test."
            )
            carbon = st.slider(
                FIELD_LABELS["organic_carbon"], *INPUT_BOUNDS["organic_carbon"],
                value=0.60, step=0.01, help="Organic carbon percentage from your soil test."
            )
        with right:
            area = st.number_input(
                FIELD_LABELS["field_area"], *INPUT_BOUNDS["field_area"],
                value=2.0, step=0.1, help="Area of the wheat field in hectares."
            )
            stage = st.selectbox(
                "Crop Stage", metadata["crop_stages"], index=1,
                help="Current growth stage of the wheat crop."
            )
        submitted = st.form_submit_button("Estimate Urea Dose", type="primary")

    if submitted:
        inputs = dict(soil_nitrogen=nitrogen, organic_carbon=carbon, field_area=area, crop_stage=stage)
        try:
            result = estimate_dose(model, metadata, inputs)
        except ValueError as error:
            st.error(str(error))
        else:
            st.subheader("Dose estimate")
            columns = st.columns(3)
            columns[0].metric("Raw model estimate", f"{result['raw_prediction']:.2f} kg/ha")
            columns[1].metric("Final suggested application rate", f"{result['recommended_rate']:.2f} kg/ha")
            columns[2].metric("Total suggested urea", f"{result['total_urea']:.2f} kg")
            st.caption(f"Maximum field quantity under the demonstration cap: {result['maximum_field_dose']:.2f} kg.")

            if result["upper_limit_exceeded"]:
                st.warning(
                    f"The raw estimate exceeds the demonstration upper limit of {limit:.2f} kg/ha. "
                    "The displayed suggestion is capped. Verify it with your local soil testing laboratory."
                )
            if result["negative_prediction"]:
                st.warning("The model returned a physically invalid negative quantity. The suggested rate is set to zero.")
            for feature in result["out_of_range_features"]:
                bounds = metadata["training_ranges"][feature]
                st.warning(
                    f"{FIELD_LABELS[feature]} is outside its training range "
                    f"({bounds['min']:.2f} to {bounds['max']:.2f}). "
                    "The model is extrapolating and the estimate may be unreliable."
                )

    with st.expander("Model comparison and training ranges"):
        st.write(f"**Selected model:** {metadata['selected_model']}. {metadata['selection_reason']}")
        for name, rmse in metadata["test_rmse_kg_ha"].items():
            st.write(f"{name} test RMSE: {rmse:.4f} kg/ha")
        st.write(f"Synthetic records: {metadata['dataset_size']}. Dataset seed: {metadata['dataset_seed']}.")
        for feature, bounds in metadata["training_ranges"].items():
            st.write(f"{FIELD_LABELS[feature]}: {bounds['min']:.2f} to {bounds['max']:.2f}")


if __name__ == "__main__":
    main()
