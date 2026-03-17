# 🚀 Tier-1 MLOps Sentiment Analysis API

A production-grade MLOps project demonstrating a complete end-to-end Sentiment Analysis pipeline using **DistilBERT**, **FastAPI**, **MLflow**, and **Docker**. This project is built with industry-standard practices including multi-stage Docker builds, structured logging, and automated CI/CD.

## 🛠️ Tech Stack
- **NLP**: [HuggingFace Transformers](https://huggingface.co/docs/transformers/index) (DistilBERT)
- **API Framework**: [FastAPI](https://fastapi.tiangolo.com/) (Asynchronous, High-performance)
- **Experiment Tracking**: [MLflow](https://mlflow.org/) (Model Registry & Metrics)
- **Validation**: [Pydantic v2](https://docs.pydantic.dev/latest/) (Strict Type Hinting)
- **Testing**: [Pytest](https://docs.pytest.org/en/latest/) & [Httpx](https://www.python-httpx.org/)
- **Containerization**: [Docker](https://www.docker.com/) (Multi-stage builds)
- **CI/CD**: [GitHub Actions](https://github.com/features/actions) (Linting, Testing, Build)

## 📂 Project Structure
```text
├── .github/workflows/   # CI/CD pipeline definitions
├── config/              # Infrastructure configuration
├── data/                # Data storage (git-ignored)
├── models/              # Fine-tuned model artifacts (git-ignored)
├── notebooks/           # EDA and experimentation
├── src/                 # Source code
│   ├── api/             # FastAPI logic (routes, schemas)
│   ├── core/            # Config, logging, constants
│   ├── models/          # Inference & model loading logic
│   ├── train/           # Training & fine-tuning scripts
│   └── utils/           # Shared utility functions
├── tests/               # Unit and integration tests
├── Dockerfile           # High-performance multi-stage build
└── requirements.txt     # Python dependencies
```

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.13+
- Virtual Environment (recommended)

### 2. Installation
```bash
# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 3. Model Training & Experiment Tracking
Fine-tune DistilBERT on the IMDB dataset and log results to MLflow:
```bash
python -m src.train.train
```
View experiments locally:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Running the API
Start the production-ready FastAPI server:
```bash
python -m uvicorn src.api.main:app --reload
```
- **API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Health Check**: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

## 🧪 Testing & Quality
Run the automated test suite:
```bash
pytest tests/ --cov=src
```

## 🐳 Docker Deployment
Build the high-performance multi-stage image:
```bash
docker build -t sentiment-ops-api:latest .
docker run -p 8000:8000 sentiment-ops-api:latest
```

## 🤖 MLOps Features
- **Singleton Predictor**: Efficiently loads model weights only once.
- **Model Registry**: Versions and manages artifacts via MLflow.
- **Structured Logging**: Production-ready observability.
- **CI/CD Integration**: Automated quality gates for code and containers.
