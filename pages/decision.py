import os
import random
from datetime import datetime

import pandas as pd
import streamlit as st

from prediction_model.model_interface import predict, predict_probabilities
from study_config import has_assistant
from .chat_page import chat_page
from .data_table import show_data_table
from .image_page import show_images

# Treatment condition only: minimum number of characters a participant had to
# type into the assistant before a decision could be submitted.
MIN_CHAT_CHARACTERS = 50

FEATURE_METADATA = {
    "N": {"unit": "kg/ha", "min": 0, "max": 140, "info": "Nitrogen content in the fertilizer (kg/ha)"},
    "P": {"unit": "kg/ha", "min": 5, "max": 145, "info": "Phosphorus content in the fertilizer (kg/ha)"},
    "K": {"unit": "kg/ha", "min": 5, "max": 205, "info": "Potassium content in the fertilizer (kg/ha)"},
    "temperature": {"unit": "°C", "min": 8.83, "max": 41.95, "info": "Mean Temperature (°C) of the region in a year"},
    "humidity": {"unit": "%", "min": 14.26, "max": 94.96, "info": "Mean relative humidity (%) of the region in a year"},
    "ph": {"unit": "pH", "min": 3.50, "max": 9.94, "info": "Current Soil pH value"},
    "rainfall": {"unit": "mm/month", "min": 5.31, "max": 298.56, "info": "Average monthly rainfall (mm) of the region"},
}

def _select_decision_id():
    if st.session_state.decision_no <= 1:
        decision_id = st.session_state.decision_no 
    else:
        while True:
            decision_id = random.randint(2, 10)
            if decision_id not in st.session_state.done_decision_ids:
                break
    return decision_id


def _load_test_case(decision_id):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(base_dir)
    test_cases_file = os.path.join(
        parent_dir, "prediction_model", "data", "test_cases.csv"
    )
    test_cases = pd.read_csv(test_cases_file)
    test_case = test_cases.iloc[decision_id - 1]
    st.session_state["true_label"] = test_case["label"]
   
    test_case = test_case.drop("label")

    return test_case.to_dict()


def _add_feature_metadata(test_case):
    """Return the test case as a table with unit, min, max and description per feature."""
    test_case_data = []
    for feature, value in test_case.items():
        if feature in FEATURE_METADATA:
            metadata = FEATURE_METADATA[feature]

            test_case_data.append(
                {
                    "Feature": feature,
                    "Current Value": value,
                    "Unit": metadata["unit"],
                    "Min": metadata["min"],
                    "Max": metadata["max"],
                    "Info": metadata["info"],
                }
            )
    df = pd.DataFrame(test_case_data).set_index("Feature")
    df = df.round(2)
    return df


def _show_test_case_table():
    if st.session_state.new_decision:
        prediction = predict(st.session_state.test_case)

        st.session_state.prediction = prediction
        st.session_state.predicted_labels.append(prediction)
    test_case_df = _add_feature_metadata(st.session_state.test_case)
    st.dataframe(test_case_df)


def initialize_decision():
    if st.session_state.new_decision:
        decision_id = _select_decision_id()
        st.session_state.test_case = _load_test_case(decision_id)
        st.session_state.decision_id = decision_id
        st.session_state.new_decision = False


def _show_decision_selector():
    probs = predict_probabilities(st.session_state.test_case)
    options_for_display = sorted(probs.keys())

    selection = st.selectbox(
        "Selection",
        options_for_display,
        index=None,
        placeholder="Select the crop to plant",
        label_visibility="collapsed",
    )


    if st.button("Submit"):
        if selection is None:
            st.error("Please select a crop to plant.")
        if has_assistant():
            # Kept as in the study deployment: once the character threshold is
            # reached, submitting without a selection raises an error (see README).
            if st.session_state.char_count < MIN_CHAT_CHARACTERS:
                st.error(
                    "Please interact more with the assistant before making a decision. "
                    f"At least {MIN_CHAT_CHARACTERS} characters. "
                    f"Current: {st.session_state.char_count} characters."
                )
            else:
                _store_decision(selection)
        elif selection is not None:
            _store_decision(selection)


def _store_decision(selection):
    decision = selection.split(" (")[0]
    st.session_state["choices"][st.session_state.decision_no] = decision
    st.session_state.decision_made = True


def show_decision():
    decision_number = str(st.session_state.decision_no)
    if decision_number not in st.session_state.decision_times:
        st.session_state.decision_times[decision_number] = {}
    if "start" not in st.session_state.decision_times[decision_number]:
        st.session_state.decision_times[decision_number][
            "start"
        ] = datetime.now().isoformat()

    st.progress(0.25 * int(st.session_state.decision_no))
    st.markdown(
        f"<p style='font-size: 20px;'> Decision {st.session_state.decision_no} "
        "of 4 </p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='font-size: 20px;'> Your task is to decide which crop is "
        "the best to sow based on the given data in the table below and the "
        "feature importance diagram on the top right.<p>",
        unsafe_allow_html=True,
    )
    if has_assistant():
        st.markdown(
            "<p style='font-size: 20px; color:red;'> On the lower right, you find "
            "the Cropify Decision Assistant that you are supposed to interact with "
            "to support your decision-making.<p>",
            unsafe_allow_html=True,
        )
    st.markdown(
        "<p style='font-size: 20px;'> Select the crop from the dropdown list "
        "and click on the Submit button. <p>",
        unsafe_allow_html=True,
    )

    with st.container():
        st.markdown("Select the crop you think is best from the dropdown list below.")
        _show_decision_selector()

    with st.container(border=has_assistant()):
        left_column, right_column = st.columns(2, gap="small", border=True)
        with left_column:
            _show_test_case_table()
        with right_column:
            show_images()

    with st.container():
        left_column, right_column = st.columns(2, gap="small", border=True)
        with left_column:
            show_data_table()
        with right_column:
            # The control condition kept this column empty.
            if has_assistant():
                st.markdown(
                    "**Cropify Decision Assistant** "
                    "(scroll down to see the input field )"
                )
                chat_page()

    st.session_state.new_decision = False

