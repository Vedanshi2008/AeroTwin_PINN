from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import json
from pathlib import Path

app = FastAPI(title="AeroTwin PINN API", version="1.0.0")

# Allow React frontend (localhost:5173) to communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "AeroTwin PINN Backend",
        "version": "1.0.0",
    }


@app.get("/mesh")
def get_sample_mesh(grid_size: int = 10):
    # Generate a 3D coordinate grid (x, y, z) for the turbine blade
    x = np.linspace(0, 1.2, grid_size)
    y = np.linspace(-0.2, 0.2, grid_size)
    z = np.linspace(0, 3.5, grid_size)

    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    points = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).tolist()

    return {
        "grid_size": grid_size,
        "total_points": len(points),
        "points": points[:100],  # Preview subset of 3D coordinates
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
