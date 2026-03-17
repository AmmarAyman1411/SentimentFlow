from pydantic import BaseModel, Field

class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="The text to analyze.")

class SentimentResponse(BaseModel):
    sentiment: str = Field(..., description="The predicted sentiment: 'POSITIVE' or 'NEGATIVE'.")
    confidence: float = Field(..., ge=0, le=1, description="The confidence score of the prediction.")
