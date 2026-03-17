from fastapi import FastAPI
from src.api.routes import sentiment
from src.core.logging import logger

app = FastAPI(
    title="Sentiment Analysis API",
    description="A production-grade sentiment analysis service using DistilBERT.",
    version="1.0.0"
)

# Register routes
app.include_router(sentiment.router, prefix="/api/v1", tags=["sentiment"])

@app.get("/health", tags=["health"])
async def health_check():
    logger.info("Health check endpoint hit.")
    return {"status": "healthy", "version": "1.0.0"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
