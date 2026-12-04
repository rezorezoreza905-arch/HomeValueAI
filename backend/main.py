from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import predict_price

app = FastAPI(
    title="HomeValue AI API",
    version="0.1.0",
    description="Educational California district-level housing estimate API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

class CaliforniaEstimate(BaseModel):
    median_income: float = Field(gt=0, le=20, description="Median income in tens of thousands of USD")
    house_age: float = Field(ge=0, le=60)
    average_rooms: float = Field(gt=0, le=20)
    average_bedrooms: float = Field(ge=0, le=10)
    population: float = Field(ge=0, le=50000)
    average_occupancy: float = Field(gt=0, le=20)
    latitude: float = Field(ge=32, le=42.5)
    longitude: float = Field(ge=-125, le=-114)

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "HomeValue AI API"}

@app.get("/api/countries")
def countries():
    return {
        "available": [{"code": "US-CA", "name": "United States — California", "currency": "USD"}],
        "coming_soon": [
            {"code": "DE", "name": "Germany"},
            {"code": "CA", "name": "Canada"},
        ],
    }

@app.post("/api/predict/us/california")
def estimate_california(payload: CaliforniaEstimate):
    values = {
        "MedInc": payload.median_income,
        "HouseAge": payload.house_age,
        "AveRooms": payload.average_rooms,
        "AveBedrms": payload.average_bedrooms,
        "Population": payload.population,
        "AveOccup": payload.average_occupancy,
        "Latitude": payload.latitude,
        "Longitude": payload.longitude,
    }
    try:
        price = predict_price(values)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Model artifact is not installed on this server.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "estimate_usd": round(price, 2),
        "currency": "USD",
        "market": "California, United States",
        "unit": "historical census-district median estimate",
        "disclaimer": "Educational estimate based on historical California district data; not an individual-home appraisal or live market price.",
    }

@app.get("/")
def home():
    return {"message": "HomeValue AI API is running. Open the frontend deployment to use the website."}
