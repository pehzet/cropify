"""Study condition switch for Cropify.

During the study, the two conditions ran as two separate deployments built from
two branches of the development repository: ``with-llm`` (treatment) and
``without-llm`` (control). This repository merges both branches into one code
base. The condition is selected in ``.streamlit/secrets.toml``::

    [study]
    GROUP = "treatment"  # or "control"

If the setting or the secrets file is missing, the treatment condition is used.
"""

import streamlit as st

TREATMENT = "treatment"
CONTROL = "control"

# Labels stored as ``group_type`` in the session exports of the study.
GROUP_TYPES = {
    TREATMENT: "Invention/with-llm",
    CONTROL: "Control/without-llm",
}


def configured_group() -> str:
    """Return the configured study condition, ``"treatment"`` or ``"control"``."""
    if not st.secrets.load_if_toml_exists():
        return TREATMENT
    group = st.secrets.get("study", {}).get("GROUP", TREATMENT)
    if group not in GROUP_TYPES:
        raise ValueError(
            f"Unknown study group {group!r} in [study] GROUP. "
            f"Use one of: {', '.join(GROUP_TYPES)}."
        )
    return group


def has_assistant() -> bool:
    """Return whether the current session shows the LLM-based decision assistant."""
    return st.session_state.group_type == GROUP_TYPES[TREATMENT]
