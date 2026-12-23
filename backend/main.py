import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware


DATA_DIR = Path(__file__).resolve().parent / "data" / "generated"
COORDINATE_GRID_FILE = DATA_DIR / "coordinate_grid.json"
TEMPERATURE_GRID_FILE = DATA_DIR / "temperature_grid.npy"

app = FastAPI(title="AeroTwin Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


def load_coordinate_grid() -> dict[str, Any]:
    try:
        with COORDINATE_GRID_FILE.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        raise HTTPException(status_code=404, detail="Coordinate grid data is unavailable") from exc


def load_temperature_grid() -> list[float]:
    try:
        temperatures = np.load(TEMPERATURE_GRID_FILE, allow_pickle=False)
        if not np.issubdtype(temperatures.dtype, np.number):
            raise ValueError("Temperature grid is not numeric")
        return temperatures.astype(float).tolist()
    except (FileNotFoundError, OSError, ValueError, EOFError) as exc:
        raise HTTPException(status_code=404, detail="Temperature grid data is unavailable") from exc


@app.get("/api/coordinates")
@app.get("/api/coordinate-grid")
@app.get("/coordinate_grid.json")
def get_coordinates() -> dict[str, Any]:
    return load_coordinate_grid()


@app.get("/api/temperatures")
@app.get("/api/temperature-data")
def get_temperatures() -> list[float]:
    return load_temperature_grid()


@app.get("/api/grid-data")
def get_grid_data() -> dict[str, Any]:
    return {
        "coordinates": load_coordinate_grid(),
        "temperatures": load_temperature_grid(),
    }
