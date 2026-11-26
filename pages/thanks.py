import streamlit as st


def thanks():
    st.title("Thank You Page")

    st.write(f"You made **{st.session_state.correct_choices}/{len(st.session_state.choices)}** correct choices.")
    st.write("You can close the tab now and return to the survey.")

