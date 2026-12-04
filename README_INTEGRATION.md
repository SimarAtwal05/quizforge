# QuizForge – Windows local setup

## Model used

- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Fine-tuning: LoRA adapter produced by the QuizForge Kaggle training run
- Inference: Hugging Face Transformers + PEFT
- The base model is downloaded automatically from Hugging Face on first backend startup and cached locally.
- The adapter is stored locally in `models/quizforge-adapter/`.

## Folder locations

```text
quizforge/
├── app/
│   └── streamlit_app.py
├── backend/
│   ├── generator.py
│   ├── main.py
│   ├── prompt.py
│   ├── schema.py
│   ├── utils.py
│   └── export.py
├── models/
│   └── quizforge-adapter/       # local adapter; do not commit to Git
├── outputs/
│   └── generated/               # generated JSON and DOCX files; do not commit
├── requirements.txt
├── setup_windows.bat
├── run_backend.bat
└── run_frontend.bat
```

## Requirements

Use Python 3.11 (recommended for compatibility with the ML packages). A CPU can run the 1.5B model if the computer has sufficient free RAM, but inference will be slower. A CUDA GPU is recommended. This setup intentionally uses regular Transformers/PEFT loading, not bitsandbytes 4-bit quantization, to avoid the common Windows bitsandbytes setup issue.

## Installation

1. Extract/merge these files into the existing cloned repository.
2. Put the adapter files (`adapter_config.json`, `adapter_model.safetensors`, tokenizer files) directly inside `models/quizforge-adapter/`.
3. Open Command Prompt or PowerShell in the repository root.
4. Run `setup_windows.bat`.
5. Run `run_backend.bat` and wait for the base model to download/load.
6. In a second terminal, run `run_frontend.bat`.
7. Open the Streamlit URL printed in the terminal (normally http://localhost:8501).

## Test

Open `http://127.0.0.1:8000/health`. It should return JSON with `"status": "ok"`.

Open `http://127.0.0.1:8000/docs` to inspect the FastAPI endpoints.

## Output storage

- Every successful generation is saved as a timestamped JSON file in `outputs/generated/`.
- Every DOCX export is saved in the same folder.
- Streamlit also offers the DOCX as a download.
- Model weights are kept under `models/quizforge-adapter/`; the base model is cached by Hugging Face in the user's cache directory, normally `%USERPROFILE%\.cache\huggingface\hub`.

## Git

The `.gitignore` excludes `models/` and `outputs/`, so neither the adapter nor generated documents are pushed to GitHub. Commit source code and documentation only.

## Notes

- The current PDF extractor handles text-based PDFs. Scanned/image-only PDFs require OCR, which is not included in this MVP.
- The generator creates one question per model call. Large question counts can take time.
- The duplicate check is a lightweight lexical similarity check, not a semantic guarantee.
- Review generated answers before using the paper for formal assessment.
