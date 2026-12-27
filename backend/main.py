import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


DATA_DIR = Path(__file__).resolve().parent / "data" / "generated"
COORDINATE_GRID_FILE = DATA_DIR / "coordinate_grid.json"
TEMPERATURE_GRID_FILE = DATA_DIR / "temperature_grid.npy"

app = FastAPI(title="AeroTwin PINN API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def invalid_query_parameters(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = [
        {
            "location": ".".join(str(part) for part in error["loc"]),
            "message": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content=jsonable_encoder(
            {"detail": "Invalid query parameters", "errors": errors}
        ),
    )


@app.middleware("http")
async def reject_unknown_query_parameters(request: Request, call_next):
    allowed_parameters = {
        "/api/coordinates": {"limit", "offset"},
        "/api/coordinate-grid": {"limit", "offset"},
        "/coordinate_grid.json": {"limit", "offset"},
        "/api/temperatures": {"limit", "offset"},
        "/api/temperature-data": {"limit", "offset"},
        "/api/grid-data": {"limit", "offset"},
        "/mesh": {"grid_size"},
        "/health": set(),
    }
    allowed = allowed_parameters.get(request.url.path)
    if allowed is not None:
        unknown = sorted(set(request.query_params.keys()) - allowed)
        if unknown:
            return JSONResponse(
                status_code=400,
                content={
                    "detail": "Unknown query parameters",
                    "parameters": unknown,
                },
            )
    return await call_next(request)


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


def paginate_coordinates(
    coordinate_grid: dict[str, Any],
    offset: int,
    limit: int | None,
) -> dict[str, Any]:
    result = dict(coordinate_grid)
    points = coordinate_grid.get("points")
    if isinstance(points, list):
        paginated = points[offset:] if limit is None else points[offset : offset + limit]
        result["points"] = paginated
        shape = coordinate_grid.get("shape")
        if isinstance(shape, list) and shape:
            result_shape = list(shape)
            result_shape[0] = len(paginated)
            result["shape"] = result_shape
    return result


def paginate_values(values: list[float], offset: int, limit: int | None) -> list[float]:
    return values[offset:] if limit is None else values[offset : offset + limit]


@app.get("/health")
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "AeroTwin PINN Backend",
        "version": "1.0.0",
    }


@app.get("/api/coordinates")
@app.get("/api/coordinate-grid")
@app.get("/coordinate_grid.json")
def get_coordinates(
    offset: int = Query(default=0, ge=0),
    limit: int | None = Query(default=None, ge=1, le=10000),
) -> dict[str, Any]:
    return paginate_coordinates(load_coordinate_grid(), offset, limit)


@app.get("/api/temperatures")
@app.get("/api/temperature-data")
def get_temperatures(
    offset: int = Query(default=0, ge=0),
    limit: int | None = Query(default=None, ge=1, le=10000),
) -> list[float]:
    return paginate_values(load_temperature_grid(), offset, limit)


@app.get("/api/grid-data")
def get_grid_data(
    offset: int = Query(default=0, ge=0),
    limit: int | None = Query(default=None, ge=1, le=10000),
) -> dict[str, Any]:
    return {
        "coordinates": paginate_coordinates(load_coordinate_grid(), offset, limit),
        "temperatures": paginate_values(load_temperature_grid(), offset, limit),
    }


@app.get("/mesh")
def get_sample_mesh(grid_size: int = Query(default=10, ge=2, le=100)):
    x = np.linspace(0, 1.2, grid_size)
    y = np.linspace(-0.2, 0.2, grid_size)
    z = np.linspace(0, 3.5, grid_size)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    points = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).tolist()
    return {
        "grid_size": grid_size,
        "total_points": len(points),
        "points": points[:100],
    }


@app.get("/experimental-preview")
def get_experimental_preview():
    preview_path = (
        Path(__file__).resolve().parent
        / "data"
        / "generated"
        / "ir_anemometry_sample.json"
    )
    with preview_path.open("r", encoding="utf-8") as preview_file:
        return json.load(preview_file)
