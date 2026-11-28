from fastapi import FastAPI, APIRouter, HTTPException
from pydantic import BaseModel, Field
from src.models.predictor import predictor
from src.core.logging import logger

app = FastAPI(
    title="Sentiment Analysis API",
    description="A production-grade sentiment analysis service using DistilBERT.",
    version="1.0.0"
)

router = APIRouter()


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="The text to analyze.")


class SentimentResponse(BaseModel):
    sentiment: str = Field(..., description="The predicted sentiment: 'POSITIVE' or 'NEGATIVE'.")
    confidence: float = Field(..., ge=0, le=1, description="The confidence score of the prediction.")


@router.post("/predict", response_model=SentimentResponse)
async def predict_sentiment(request: SentimentRequest):
    logger.info(f"Received prediction request for text length: {len(request.text)}")
    try:
        prediction = predictor.predict(request.text)
        return SentimentResponse(**prediction)
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail="An error occurred during sentiment analysis.")


app.include_router(router, prefix="/api/v1", tags=["sentiment"])


@app.get("/health", tags=["health"])
async def health_check():
    logger.info("Health check endpoint hit.")
    return {"status": "healthy", "version": "1.0.0"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
