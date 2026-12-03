# QuizForge: Automated Question Paper and Quiz Generator

(Fill this in as you go. Final README needs: overview, features, stack, setup, architecture diagram,
dataset and model details with licences, evaluation results, limitations, team contributions,
AI-assistant disclosure, live URL.)

## Run locally (no model needed, mock mode)
    pip install -r requirements.txt
    MOCK=1 uvicorn backend.main:app --port 8000
    streamlit run app/streamlit_app.py
