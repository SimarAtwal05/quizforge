FROM python:3.11-slim
RUN apt-get update && apt-get install -y build-essential cmake && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV API_URL=http://localhost:8000
EXPOSE 7860
CMD uvicorn backend.main:app --host 0.0.0.0 --port 8000 & streamlit run app/streamlit_app.py --server.port 7860 --server.address 0.0.0.0
