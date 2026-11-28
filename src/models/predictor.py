import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.core.config import MODEL_DIR, MODEL_NAME, BASE_MODEL, MAX_LENGTH
from src.core.logging import logger

_model = None
_tokenizer = None
_device = None


def _load_model():
    global _model, _tokenizer, _device
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = MODEL_DIR / MODEL_NAME

    if not model_path.exists():
        logger.warning(f"Model not found at {model_path}, loading base model")
        model_path = BASE_MODEL

    logger.info(f"Loading model from {model_path} on {_device}")
    _tokenizer = AutoTokenizer.from_pretrained(model_path)
    _model = AutoModelForSequenceClassification.from_pretrained(model_path)
    _model.to(_device)
    _model.eval()


def predict(text: str) -> dict:
    if _model is None:
        _load_model()

    inputs = _tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True
    ).to(_device)

    with torch.no_grad():
        outputs = _model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        confidence, predicted = torch.max(probs, dim=-1)

    sentiment = "POSITIVE" if predicted.item() == 1 else "NEGATIVE"
    return {
        "sentiment": sentiment,
        "confidence": round(confidence.item(), 4)
    }


class SentimentPredictor:
    def predict(self, text: str) -> dict:
        return predict(text)


predictor = SentimentPredictor()
