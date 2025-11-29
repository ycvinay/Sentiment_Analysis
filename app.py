from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from src.predict import predict
import os

app = FastAPI()

class TextRequest(BaseModel):
    text: str
    model_path: str = "models/sentiment_model.pkl"

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def read_index():
    return FileResponse('static/index.html')

@app.post("/predict")
async def predict_sentiment(request: TextRequest):
    try:
        result = predict(request.text, request.model_path)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
