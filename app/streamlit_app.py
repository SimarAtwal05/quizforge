import os
import requests
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="QuizForge", page_icon="📝", layout="wide")
st.title("QuizForge")
st.caption("Generate MCQs and descriptive questions from your learning material.")

with st.sidebar:
    st.header("Question paper settings")
    n_mcq = st.number_input("Number of MCQs", min_value=0, max_value=20, value=5)
    n_desc = st.number_input("Number of descriptive questions", min_value=0, max_value=10, value=2)
    diff = st.selectbox("Difficulty", ["mixed", "easy", "medium", "hard"])
    with_answers = st.checkbox("Include answer key in downloaded document", value=True)

uploaded = st.file_uploader(
    "Upload your learning material",
    type=["pdf", "docx", "txt"],
    help="Text-based PDFs, Word documents and text files are supported. Scanned PDFs need OCR."
)
topics_in = st.text_input(
    "Topics (comma separated)",
    placeholder="e.g. Neural Networks, Backpropagation, CNN"
)

if "questions" not in st.session_state:
    st.session_state.questions = []
if "coverage" not in st.session_state:
    st.session_state.coverage = {}
if "stats" not in st.session_state:
    st.session_state.stats = {}

if st.button("Generate question paper", type="primary", use_container_width=True):
    if uploaded is None:
        st.error("Please upload a document.")
    elif n_mcq + n_desc < 1:
        st.error("Select at least one question.")
    elif not topics_in.strip():
        st.error("Enter at least one topic.")
    else:
        try:
            with st.spinner("Extracting document text..."):
                response = requests.post(
                    f"{API}/extract",
                    files={"file": (uploaded.name, uploaded.getvalue())},
                    timeout=120
                )
                response.raise_for_status()
                extracted = response.json()

            st.success(f"Extracted {extracted['word_count']:,} words.")

            with st.spinner("Generating your question paper..."):
                response = requests.post(
                    f"{API}/generate",
                    json={
                        "text": extracted["text"],
                        "topics": [x.strip() for x in topics_in.split(",") if x.strip()],
                        "n_mcq": int(n_mcq),
                        "n_descriptive": int(n_desc),
                        "difficulty": diff
                    },
                    timeout=1800
                )
                response.raise_for_status()
                result = response.json()

            st.session_state.questions = result["questions"]
            st.session_state.coverage = result["coverage"]
            st.session_state.stats = result["stats"]
            st.session_state.with_answers = with_answers

        except requests.HTTPError as exc:
            detail = exc.response.text if exc.response is not None else str(exc)
            st.error(f"Backend error: {detail}")
        except requests.ConnectionError:
            st.error("Cannot connect to the backend. Start FastAPI in a separate terminal.")
        except requests.Timeout:
            st.error("The request timed out. Try fewer questions or a shorter document.")
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")

questions = st.session_state.questions
if questions:
    st.divider()
    st.subheader("Generated question paper")
    st.caption(f"{len(questions)} questions generated")
    st.subheader("Topic coverage")
    st.bar_chart(st.session_state.coverage)
    st.caption(f"Generation statistics: {st.session_state.stats}")

    for index, question in enumerate(questions, start=1):
        st.markdown(
            f"**Q{index}. {question['question']}**  "
            f"`{question['topic']}` `{question['difficulty']}`"
        )
        if question.get("options"):
            for letter, option in zip("ABCD", question["options"]):
                st.write(f"{letter}) {option}")
        with st.expander("View answer and explanation"):
            st.write(f"**Answer:** {question['answer']}")
            if question.get("explanation"):
                st.write(f"**Explanation:** {question['explanation']}")

    try:
        export_response = requests.post(
            f"{API}/export",
            params={"with_answers": str(st.session_state.get("with_answers", True)).lower()},
            json=questions,
            timeout=120
        )
        export_response.raise_for_status()
        st.download_button(
            "Download question paper (DOCX)",
            data=export_response.content,
            file_name="QuizForge_Question_Paper.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True
        )
        st.caption("A copy is also saved in outputs/generated/ on the backend computer.")
    except Exception as exc:
        st.warning(f"Questions were generated, but DOCX export failed: {exc}")
