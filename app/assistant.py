import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_core import LocalRAG

st.set_page_config(page_title="CampusPilot AI", page_icon="🎓", layout="wide")
st.title("🎓 CampusPilot AI")
st.caption("Private, on-device answers from your university document — with page-level evidence.")

@st.cache_resource
def get_engine():
    return LocalRAG()

try:
    engine = get_engine()
    st.success("Local model and document index are ready. Questions are processed on this device.")
except Exception as exc:
    st.error(str(exc))
    st.info("Complete the README setup steps, add docs/source.pdf (40+ pages), and download the GGUF model.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input("Ask about curriculum, courses, credits, outcomes or regulations…")
if question:
    st.session_state.history.append((question, engine.answer(question)))

for prompt, result in st.session_state.history:
    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        st.write(result["answer"])
        if result.get("sources"):
            with st.expander("Evidence used — source pages"):
                for source in result["sources"]:
                    st.markdown(f"**Page {source['page']}**")
                    st.write(source["text"])
