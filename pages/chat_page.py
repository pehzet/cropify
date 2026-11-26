import re

import streamlit as st


def get_assistant_response(msg):
    return st.session_state.assistant.chat(msg)


def _remove_images_from_text(text):
    """
    Remove Markdown images with embedded base64 PNG data from the text.

    :param text: The original text to clean.
    :return: The cleaned text without embedded images.
    """
    cleaned_text = re.sub(r"!\[.*?\]\(data:image/png;base64,.*?\)", "", text, flags=re.DOTALL)
    return cleaned_text


def get_messages():
    messages = st.session_state.assistant.get_messages()
    extracted_messages = []

    for message in messages[2:]:
        role = message.get("role")
        content = message.get("content")
        if content is None or (
            isinstance(content, str)
            and content.startswith("{")
            and content.endswith("}")
        ):
            continue

        if role in ["user", "assistant"]:
            extracted_messages.append(
                {
                    "role": role,
                    "content": _remove_images_from_text(content),
                }
            )

    return extracted_messages




def chat_page():
    msgs = get_messages()
    chat_placeholder = st.empty()

    def render_chat(msgs, new_msg=None):
        with chat_placeholder.container(height=500, border=False):
            with st.chat_message("assistant"):
                st.markdown("If you have any questions, feel free to ask me.")
            for msg in msgs:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
            if new_msg:
                with st.chat_message("user"):
                    st.markdown(new_msg)

    render_chat(msgs)
    if prompt := st.chat_input("I'm your Decision Assistant. How can I support you?"):
        st.session_state.char_count += len(prompt)

        render_chat(msgs, prompt)

        with st.spinner("Be right back..."):
            get_assistant_response(prompt)

        st.rerun()
