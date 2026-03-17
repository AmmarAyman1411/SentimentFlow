from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

class Settings(BaseSettings):
    # Project Paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent
    MODEL_DIR: Path = PROJECT_ROOT / "models"
    DATA_DIR: Path = PROJECT_ROOT / "data"

    # MLflow Config
    MLFLOW_TRACKING_URI: str = "sqlite:///mlflow.db"
    MLFLOW_EXPERIMENT_NAME: str = "Sentiment-Analysis-DistilBERT"

    # Model Config
    BASE_MODEL: str = "distilbert-base-uncased"
    MODEL_NAME: str = "sentiment-distilbert"
    
    # Training Hyperparameters
    BATCH_SIZE: int = 16
    LEARNING_RATE: float = 2e-5
    EPOCHS: int = 1
    MAX_LENGTH: int = 128

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
