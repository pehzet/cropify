import json
import os

import pandas as pd
import streamlit as st

from .data_table import show_data_table


def show_explanation():
    last_key = next(reversed(st.session_state.choices))
    selected_label = st.session_state.choices[last_key]
    true_label = st.session_state.true_label
    test_case = st.session_state.test_case
    if selected_label == true_label:
        st.success("Contragulations! Your choice is correct! 🎉")
        st.session_state.current_choice_is_correct = True
    else:
        st.session_state.current_choice_is_correct = False
        st.error("Your choice is incorrect. Here is an Explanation")
    st.markdown(f"**Your answer:** {selected_label}")
    st.markdown(f"**Correct answer:** {true_label}")
    st.markdown("__"*20)
    st.markdown("**Case Features:**")
    df = pd.DataFrame(test_case.items(), columns=["Feature", "Value"])
    df = df.set_index("Feature")
    st.dataframe(
        df,
        column_config={"widgets": st.column_config.Column(width="medium")},
    )
    st.markdown("__"*20)
    show_data_table()
    st.markdown("__"*20)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    crop_path = os.path.join(current_dir, "crop_explanations.json")

    with open(crop_path, "r", encoding="utf-8") as f:
        crop_info = json.load(f)

    explanation = crop_info.get(true_label, "No explanation found for this crop.")

    st.markdown("**Explanation:**")
    st.write(explanation)


    st.write("If you have read the explanation, please click the button below to continue.")
    if st.button("Continue"):
        st.session_state.decision_completed = True
        st.rerun()


