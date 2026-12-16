
import os
import html
import requests
import streamlit as st
import random

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

API = st.secrets.get(
    "API_URL",
    os.getenv("API_URL", "http://127.0.0.1:8000")
).rstrip("/")
# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f8f7ff 0%, #fff9f3 50%, #f0f7ff 100%);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

h1, h2, h3 {
    font-family: 'Outfit', sans-serif !important;
    color: #242044;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #29204f 0%, #423178 100%);
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

[data-testid="stSidebar"] input,
[data-testid="stSidebar"] [data-baseweb="select"] {
    color: #242044 !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #242044 !important;
}

.hero {
    background: linear-gradient(115deg, #7255df 0%, #a04ee8 48%, #f18b72 100%);
    padding: 34px 38px;
    border-radius: 25px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 12px 35px rgba(111, 77, 202, 0.18);
}

.hero h1 {
    color: white !important;
    font-size: 2.55rem;
    margin: 0;
    font-weight: 800;
}

.hero p {
    color: #f4edff;
    font-size: 1.05rem;
    margin-top: 9px;
    margin-bottom: 0;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.18);
    border: 1px solid rgba(255,255,255,0.28);
    padding: 6px 13px;
    border-radius: 30px;
    font-size: 0.78rem;
    font-weight: 700;
    margin-bottom: 15px;
}

.section-label {
    color: #7255df;
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    margin-bottom: 5px;
}

.info-card {
    background: white;
    padding: 19px;
    border-radius: 18px;
    border: 1px solid #eeeafa;
    box-shadow: 0 5px 18px rgba(48, 36, 94, 0.045);
    min-height: 105px;
}

.info-card .number {
    font-family: 'Outfit', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    color: #34265e;
}

.info-card .label {
    color: #827b9a;
    font-size: 0.85rem;
    font-weight: 600;
}

.question-heading {
    color: #302653;
    font-size: 1.04rem;
    font-weight: 700;
    line-height: 1.6;
}

.topic-chip {
    display: inline-block;
    background: #eee9ff;
    color: #684bc1;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.76rem;
    font-weight: 700;
    margin: 5px 5px 5px 0;
}

.difficulty-chip {
    display: inline-block;
    background: #fff0df;
    color: #bd6a27;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.76rem;
    font-weight: 700;
    margin: 5px 5px 5px 0;
}

.stButton > button {
    border-radius: 12px;
    font-weight: 700;
    min-height: 45px;
    border: none;
    transition: 0.2s ease;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(100deg, #7655df, #a14fe5);
    color: white;
    box-shadow: 0 5px 15px rgba(117, 83, 215, 0.2);
}

.stButton > button:hover {
    transform: translateY(-2px);
    border: none;
    box-shadow: 0 7px 18px rgba(80, 60, 140, 0.14);
}

div[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #c9baf5;
    border-radius: 17px;
    padding: 13px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border-radius: 16px;
    border: 1px solid #eeeafa;
}

div[data-testid="stExpander"] {
    background: #fbfaff;
    border: 1px solid #eeeafa;
    border-radius: 12px;
}

hr {
    border-color: #e9e4f5;
}

.small-note {
    color: #89829f;
    font-size: 0.82rem;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "questions": [],
    "coverage": {},
    "stats": {},
    "with_answers": True,
    "export_data": None,
    "export_error": None,
    "source_filename": None,
    "word_count": 0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("## 🎓 QuizForge")
    st.caption("Your AI-powered exam companion")

    st.divider()

    st.markdown("### ⚙️ Quiz settings")

    n_mcq = st.number_input(
        "📝 Number of MCQs",
        min_value=0,
        max_value=20,
        value=5,
        step=1
    )

    n_desc = st.number_input(
        "📚 Descriptive questions",
        min_value=0,
        max_value=10,
        value=2,
        step=1
    )

    diff = st.selectbox(
        "🎯 Difficulty level",
        ["mixed", "easy", "medium", "hard"],
        index=0
    )

    with_answers = st.checkbox(
        "Include answer key in DOCX",
        value=True
    )

    st.divider()

    st.markdown("### 💡 Quick tips")
    st.caption("• Upload clear study material.")
    st.caption("• Enter specific topics for better results.")
    st.caption("• Use mixed difficulty for balanced practice.")
    st.caption("• Download your paper as a Word document.")

    st.divider()

    st.markdown(
        "<p style='text-align:center;color:#d8cef8;font-size:12px;'>"
        "Made for smarter learning ✨<br>QuizForge AI"
        "</p>",
        unsafe_allow_html=True
    )


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-tag">✨ AI-POWERED LEARNING STUDIO</div>
    <h1>Learn smarter. Practice better.</h1>
    <p>
        Turn your notes, textbooks and study material into
        exam-ready questions in just a few clicks.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# TOP SUMMARY CARDS
# --------------------------------------------------

total_generated = len(st.session_state.questions)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="info-card">
        <div class="label">🧠 AI QUESTION GENERATOR</div>
        <div class="number">Smart</div>
        <div class="label">Questions from your material</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="info-card">
        <div class="label">📄 QUESTIONS GENERATED</div>
        <div class="number">{total_generated}</div>
        <div class="label">In your current question paper</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="info-card">
        <div class="label">⚡ EXPORT FORMAT</div>
        <div class="number">DOCX</div>
        <div class="label">Ready for editing and printing</div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------

st.markdown("---")
st.markdown('<div class="section-label">STEP 01</div>', unsafe_allow_html=True)
st.header("📂 Upload your study material")
st.caption("Start by uploading the document you want QuizForge to learn from.")

uploaded = st.file_uploader(
    "Drop your PDF, DOCX or TXT file here",
    type=["pdf", "docx", "txt"],
    help="Text-based PDFs, Word documents and text files are supported. Scanned PDFs need OCR."
)

if uploaded:
    st.success(f"📎 Selected file: {uploaded.name}")
    st.caption(f"File size: {uploaded.size / 1024:.1f} KB")


# --------------------------------------------------
# TOPIC INPUT
# --------------------------------------------------

st.markdown("---")
st.markdown('<div class="section-label">STEP 02</div>', unsafe_allow_html=True)
st.header("🎯 Choose your topics")
st.caption("Tell QuizForge which concepts should be covered in your question paper.")

topics_in = st.text_input(
    "Topics (separate multiple topics with commas)",
    placeholder="e.g. Neural Networks, Backpropagation, CNN, Deep Learning"
)

if topics_in.strip():
    topic_list = [x.strip() for x in topics_in.split(",") if x.strip()]
    chips = "".join(
        f'<span class="topic-chip">{html.escape(topic)}</span>'
        for topic in topic_list
    )
    st.markdown(chips, unsafe_allow_html=True)


# --------------------------------------------------
# GENERATE QUESTION PAPER
# --------------------------------------------------

st.markdown("---")
st.markdown('<div class="section-label">STEP 03</div>', unsafe_allow_html=True)
st.header("🚀 Generate your question paper")

left, right = st.columns([3, 1])

with left:
    st.caption(
        f"Your paper will contain {int(n_mcq)} MCQs and "
        f"{int(n_desc)} descriptive questions."
    )

with right:
    st.caption(f"Difficulty: **{diff.title()}**")

generate_clicked = st.button(
    "✨ Generate my question paper",
    type="primary",
    use_container_width=True
)

if generate_clicked:
    if uploaded is None:
        st.error("Please upload a document first.")

    elif n_mcq + n_desc < 1:
        st.error("Please select at least one question.")

    elif not topics_in.strip():
        st.error("Please enter at least one topic.")

    else:
        try:
            # Clear previous export when generating a new paper.
            st.session_state.export_data = None
            st.session_state.export_error = None

            with st.spinner("📖 Reading and extracting your document..."):
                response = requests.post(
                    f"{API}/extract",
                    files={
                        "file": (
                            uploaded.name,
                            uploaded.getvalue()
                        )
                    },
                    timeout=120
                )
                response.raise_for_status()
                extracted = response.json()

            st.toast(
                f"Extracted {extracted['word_count']:,} words!",
                icon="📚"
            )

            with st.spinner(
                "🧠 QuizForge is creating and checking your questions. "
                "This may take a few minutes..."
            ):
                response = requests.post(
                    f"{API}/generate",
                    json={
                        "text": extracted["text"],
                        "topics": [
                            x.strip()
                            for x in topics_in.split(",")
                            if x.strip()
                        ],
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
            st.session_state.source_filename = uploaded.name
            st.session_state.word_count = extracted["word_count"]

            st.success("🎉 Your question paper has been generated!")
            st.balloons()

        except requests.HTTPError as exc:
            response = exc.response

            st.error(
                f"Backend HTTP error: {response.status_code if response else 'Unknown'}"
                )

            if response is not None:
                st.code(
                    f"URL: {response.url}\n"
                    f"Status: {response.status_code}\n"
                    f"Response: {response.text[:3000]!r}",
                    language="text"
                    )
            else:
                st.exception(exc)

        except requests.ConnectionError as exc:
            st.error("Cannot connect to QuizForge backend.")
            st.code(
                f"Backend URL: {API}\nError: {exc}",
                language="text"
            )

        except requests.Timeout:
            st.error(
                "The request timed out. "
                "Try fewer questions or a shorter document."
            )

        except Exception as exc:
            st.error(f"Something went wrong: {exc}")


# --------------------------------------------------
# GENERATED QUESTION PAPER
# --------------------------------------------------

questions = st.session_state.questions

if questions:
    st.markdown("---")
    st.markdown(
        '<div class="section-label">YOUR RESULTS</div>',
        unsafe_allow_html=True
    )
    st.header("🎉 Your question paper is ready!")

    st.caption(
        f"Source: {st.session_state.source_filename or 'Study material'}"
        f"  •  {st.session_state.word_count:,} words extracted"
    )

    mcq_count = sum(
        1 for q in questions if q.get("options")
    )
    desc_count = len(questions) - mcq_count

    m1, m2, m3 = st.columns(3)

    m1.metric("Total questions", len(questions), "Generated")
    m2.metric("Multiple-choice", mcq_count, "MCQs")
    m3.metric("Descriptive", desc_count, "Written answers")

    # --------------------------------------------------
    # TOPIC COVERAGE
    # --------------------------------------------------

    st.subheader("📊 Topic coverage")

    coverage = st.session_state.coverage

    if coverage:
        st.bar_chart(coverage)
    else:
        st.info("Topic coverage information is not available.")

    with st.expander("🔍 View generation statistics"):
        st.json(st.session_state.stats)

    # --------------------------------------------------
    # QUESTION CARDS
    # --------------------------------------------------

    st.markdown("---")
    st.subheader("📖 Explore your questions")

    for index, question in enumerate(questions, start=1):
        topic = html.escape(str(question.get("topic", "General")))
        difficulty = html.escape(
            str(question.get("difficulty", "Mixed")).title()
        )
        question_text = html.escape(
            str(question.get("question", "Question unavailable"))
        )

        with st.container(border=True):
            st.markdown(
                f"""
                <div>
                    <span class="topic-chip">{topic}</span>
                    <span class="difficulty-chip">{difficulty}</span>
                </div>
                <div class="question-heading">
                    Q{index}. {question_text}
                </div>
                """,
                unsafe_allow_html=True
            )

            options = question.get("options") or []

            if options:
                for letter, option in zip("ABCD", options):
                    st.markdown(
                        f"**{letter}.** {option}"
                    )

            with st.expander("💡 View answer and explanation"):
                st.markdown(
                    f"**Correct answer:** "
                    f"{question.get('answer', 'Not available')}"
                )

                explanation = question.get("explanation", "")

                if explanation:
                    st.markdown("**Explanation**")
                    st.write(explanation)

    # --------------------------------------------------
    # DOCX EXPORT
    # --------------------------------------------------

    st.markdown("---")
    st.markdown(
        '<div class="section-label">FINAL STEP</div>',
        unsafe_allow_html=True
    )
    st.header("📥 Download your question paper")
    st.caption(
        "Export your generated questions into an editable Word document."
    )

    st.info(
        "Answer key setting: "
        + (
            "Included in the downloaded document."
            if st.session_state.with_answers
            else "Excluded from the downloaded document."
        )
    )

    if st.button(
        "📄 Prepare DOCX download",
        type="primary",
        use_container_width=True
    ):
        try:
            with st.spinner("Preparing your Word document..."):
                export_response = requests.post(
                    f"{API}/export",
                    params={
                        "with_answers": str(
                            st.session_state.with_answers
                        ).lower()
                    },
                    json=questions,
                    timeout=120
                )

                export_response.raise_for_status()

                st.session_state.export_data = export_response.content
                st.session_state.export_error = None

        except requests.HTTPError as exc:
            detail = (
                exc.response.text
                if exc.response is not None
                else str(exc)
            )
            st.session_state.export_error = (
                f"DOCX export failed: {detail}"
            )

        except requests.ConnectionError:
            st.session_state.export_error = (
                "Cannot connect to the backend for DOCX export."
            )

        except requests.Timeout:
            st.session_state.export_error = (
                "DOCX export timed out. Please try again."
            )

        except Exception as exc:
            st.session_state.export_error = (
                f"DOCX export failed: {exc}"
            )

    if st.session_state.export_error:
        st.error(st.session_state.export_error)

    if st.session_state.export_data:
        st.success("Your Word document is ready!")

        st.download_button(
            "⬇️ Download QuizForge Question Paper",
            data=st.session_state.export_data,
            file_name="QuizForge_Question_Paper.docx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            ),
            use_container_width=True
        )

        st.caption(
            "A copy is also saved in outputs/generated/ "
            "on the backend computer."
        )

    if st.button("🗑️ Clear generated paper"):
        st.session_state.questions = []
        st.session_state.coverage = {}
        st.session_state.stats = {}
        st.session_state.export_data = None
        st.session_state.export_error = None
        st.session_state.source_filename = None
        st.session_state.word_count = 0
        st.rerun()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")
st.markdown(
    """
    <div style="text-align:center;padding:15px 0 5px 0;">
        <div style="font-size:18px;font-weight:800;color:#7255df;">
            🎓 QuizForge
        </div>
        <div style="font-size:12px;color:#928ba8;">
            Turn your learning material into smarter practice.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

