# 🔁 SentimentFlow — Self-Improving Sentiment Analysis API

A production-grade MLOps project demonstrating a complete end-to-end Sentiment Analysis pipeline. Built with **DistilBERT**, **FastAPI**, **MLflow**, and **Docker**. Fine-tuned on IMDB (5000 samples, 3 epochs, 84.2% accuracy). Includes structured logging, automated CI/CD, and a feedback loop design for continuous model improvement.

## 🛠️ Tech Stack
- **NLP**: [HuggingFace Transformers](https://huggingface.co/docs/transformers/index) (DistilBERT, fine-tuned on IMDB)
- **API Framework**: [FastAPI](https://fastapi.tiangolo.com/) (Asynchronous, High-performance)
- **Experiment Tracking**: [MLflow](https://mlflow.org/) (Model Registry & Metrics)
- **Validation**: [Pydantic v2](https://docs.pydantic.dev/latest/) (Strict Type Hinting)
- **Testing**: [Pytest](https://docs.pytest.org/en/latest/) & [Httpx](https://www.python-httpx.org/)
- **Containerization**: [Docker](https://www.docker.com/) (Optimized single-stage build)
- **CI/CD**: [GitHub Actions](https://github.com/features/actions) (Linting, Testing, Build)

## 📂 Project Structure
```text
├── .github/workflows/   # CI/CD pipeline definitions
├── src/                 # Source code
│   ├── api/             # FastAPI logic (routes & schemas in main.py)
│   ├── core/            # Config, logging
│   ├── models/          # Inference & model loading logic
│   └── train/           # Training scripts
├── tests/               # Unit and integration tests
├── Dockerfile           # Optimized production image
├── docker-compose.yml   # Local development stack
└── requirements.txt     # Python dependencies
```

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- Virtual Environment (recommended)

### 2. Installation
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1  # Windows
pip install -r requirements.txt
```

### 3. Train the Model
Fine-tune DistilBERT on IMDB (5000 samples, 3 epochs, ~84% accuracy):
```bash
python -m src.train.train
```
View experiments:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Run the API
```bash
python -m uvicorn src.api.main:app --reload
```
- **API Docs**: http://127.0.0.1:8000/docs
- **Health Check**: http://127.0.0.1:8000/health
- **Predict**: `POST /api/v1/predict` with `{"text": "I love this!"}`

### 5. Test
```bash
pytest tests/ --cov=src
```

## 🐳 Docker
```bash
docker build -t sentimentflow:latest .
docker run -p 8000:8000 sentimentflow:latest
```

## 🤖 MLOps Features
- **Fine-tuned Model**: DistilBERT trained on IMDB (84.2% accuracy)
- **Lazy-loaded Predictor**: Efficiently loads model weights on first request
- **Model Registry**: Versions and manages artifacts via MLflow
- **Structured Logging**: Production-ready observability
- **CI/CD Integration**: Automated quality gates for code and containers