import os

import streamlit as st


def show_images():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(base_dir)
    image1_path = os.path.join(parent_dir, "images", "shap_global_bar.png")
    col1, col2 = st.columns(2)
    with col1:
        st.image(image1_path, caption="Feature Importance", use_container_width=True)

    with col2:
        st.markdown(
            "The image shows the overall feature importance for the "
            "decision-making process of the model. It highlights which features "
            "are generally most influential across all decisions."
        )
