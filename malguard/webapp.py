"""Optional Streamlit interface. Files are inspected statically and removed after analysis."""
import os
import tempfile

import streamlit as st

from malguard.core import MAX_FILE_SIZE_BYTES, predict_file

st.set_page_config(page_title="MalGuard | Static Malware Triage", page_icon="🛡️", layout="wide")
st.title("🛡️ MalGuard — Explainable Static PE Triage")
st.caption("Static metadata + a trained Random Forest baseline. Uploaded files are never executed.")
st.warning(
    "Use only files you are authorized to inspect. A benign-like score does not establish that a file is safe."
)
st.info(
    "Only load a model bundle that you trust. Model files created with joblib can run code when loaded."
)

model_path = st.text_input("Trusted model bundle path", "models/malguard.joblib")
uploaded = st.file_uploader(
    "Choose a Windows PE file",
    type=["exe", "dll", "sys", "ocx", "scr", "bin"],
)

if uploaded and st.button("Analyze file", type="primary"):
    tmp_path = None
    try:
        if uploaded.size == 0:
            raise ValueError("The uploaded file is empty.")
        if uploaded.size > MAX_FILE_SIZE_BYTES:
            raise ValueError("File exceeds the 100 MiB analysis limit.")

        suffix = os.path.splitext(uploaded.name)[1] or ".bin"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = tmp.name

        result = predict_file(tmp_path, model_path)
        left, right = st.columns(2)
        left.metric("Model verdict", result["verdict"])
        right.metric("Malicious-like score", f'{result["malicious_probability"]:.1%}')
        st.code(f'SHA-256: {result["sha256"]}')
        st.subheader("Global model feature importance")
        st.caption(
            "These scores describe overall model behavior; they are not per-file causal explanations."
        )
        st.dataframe(result["global_feature_importance"], use_container_width=True)
        st.info(result["limitations"])
    except Exception as exc:
        st.error(f"Analysis could not be completed: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
