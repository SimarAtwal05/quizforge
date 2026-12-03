import os
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="QuizForge", layout="wide")
st.title("QuizForge: Question Paper and Quiz Generator")

with st.sidebar:
    n_mcq = st.number_input("MCQs", 0, 20, 5)
    n_desc = st.number_input("Descriptive", 0, 10, 2)
    diff = st.selectbox("Difficulty", ["mixed", "easy", "medium", "hard"])

file = st.file_uploader("Upload syllabus or notes (PDF or TXT)", type=["pdf", "txt"])
topics_in = st.text_input("Topics (comma separated)", "")

if "questions" not in st.session_state:
    st.session_state.questions = []

if st.button("Generate", type="primary"):
    if not file:
        st.error("Please upload a file first.")
    elif not topics_in.strip():
        st.error("Please enter at least one topic.")
    else:
        try:
            with st.spinner("Reading file..."):
                r = requests.post(f"{API}/extract", files={"file": (file.name, file.getvalue())}, timeout=60)
                r.raise_for_status()
                text = r.json()["text"]
            with st.spinner("Generating questions (this can take a few minutes)..."):
                r = requests.post(f"{API}/generate", json={
                    "text": text, "topics": [t.strip() for t in topics_in.split(",") if t.strip()],
                    "n_mcq": n_mcq, "n_descriptive": n_desc, "difficulty": diff}, timeout=900)
                r.raise_for_status()
                res = r.json()
            st.session_state.questions = res["questions"]
            st.session_state.coverage = res["coverage"]
            st.session_state.stats = res["stats"]
        except requests.HTTPError as e:
            st.error(f"Error: {e.response.text}")
        except Exception as e:
            st.error(f"Something went wrong: {e}")

qs = st.session_state.questions
if qs:
    st.subheader("Topic coverage")
    st.bar_chart(st.session_state.coverage)
    st.caption(f"Stats: {st.session_state.stats}")
    for i, q in enumerate(qs, 1):
        st.markdown(f"**Q{i}. {q['question']}**  `{q['topic']}` `{q['difficulty']}`")
        if q.get("options"):
            for l, o in zip("ABCD", q["options"]):
                st.write(f"{l}) {o}")
        with st.expander("Answer"):
            st.write(q["answer"])
            st.caption(q.get("explanation", ""))
    r = requests.post(f"{API}/export", json=qs, timeout=60)
    if r.ok:
        st.download_button("Download DOCX", r.content, "paper.docx")
