
import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRID_DIR = PROJECT_ROOT / "results" / "temperature_grid"
GRID_PATH = GRID_DIR / "temperature_grid.npy"
METADATA_PATH = GRID_DIR / "temperature_grid_metadata.json"

app = FastAPI(
    title="AeroTwin PINN API",
    description="API for the synthetic PINN heat-transfer predictions.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["GET"],
    allow_headers=["*"],
)


def load_grid_data():
    if not GRID_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Temperature grid is missing. Run "
            "'python -m backend.export_temperature_grid' first."
        )

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    temperature_grid = np.load(GRID_PATH, allow_pickle=False)

    expected_shape = tuple(metadata["grid_shape"])

    if temperature_grid.shape != expected_shape:
        raise ValueError("Temperature grid shape does not match metadata.")

    if not np.isfinite(temperature_grid).all():
        raise ValueError("Temperature grid contains invalid values.")

    return temperature_grid, metadata


@app.get("/api/health")
def health_check():
    try:
        load_grid_data()
        return {
            "status": "healthy",
            "grid_available": True,
        }
    except (FileNotFoundError, ValueError, OSError):
        return {
            "status": "unavailable",
            "grid_available": False,
        }


@app.get("/api/metadata")
def get_metadata():
    try:
        _, metadata = load_grid_data()
        return metadata
    except (FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/api/temperature")
def get_temperature(
    time_s: float = Query(..., ge=0.0, le=10.0)
):
    try:
        temperature_grid, metadata = load_grid_data()
    except (FileNotFoundError, ValueError, OSError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    time_values = metadata["time_coordinates_s"]

    matching_indices = [
        index
        for index, value in enumerate(time_values)
        if np.isclose(value, time_s, atol=1e-6)
    ]

    if not matching_indices:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported time. Available values: {time_values}",
        )

    time_index = matching_indices[0]
    temperature_slice = temperature_grid[time_index]

    return {
        "time_s": float(time_values[time_index]),
        "temperature_unit": metadata["temperature_unit"],
        "x_coordinates_m": metadata["x_coordinates_m"],
        "y_coordinates_m": metadata["y_coordinates_m"],
        "temperature_K": temperature_slice.tolist(),
        "minimum_temperature_K": float(temperature_slice.min()),
        "maximum_temperature_K": float(temperature_slice.max()),
        "grid_rows": int(temperature_slice.shape[0]),
        "grid_columns": int(temperature_slice.shape[1]),
    }
