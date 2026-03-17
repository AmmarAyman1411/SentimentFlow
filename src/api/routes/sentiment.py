from fastapi import APIRouter, HTTPException
from src.api.schemas.sentiment import SentimentRequest, SentimentResponse
from src.models.predictor import SentimentPredictor
from src.core.logging import logger

router = APIRouter()
predictor = SentimentPredictor()

@router.post("/predict", response_model=SentimentResponse)
async def predict_sentiment(request: SentimentRequest):
    logger.info(f"Received prediction request for text length: {len(request.text)}")
    try:
        prediction = predictor.predict(request.text)
        return SentimentResponse(**prediction)
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail="An error occurred during sentiment analysis.")
