# AeroTwin Backend API

The backend runs with `uvicorn backend.main:app --reload` from the repository root.

## Endpoints

| Method | Path | Query parameters | Response |
| --- | --- | --- | --- |
| `GET` | `/health` | None | Backend status metadata |
| `GET` | `/api/coordinates` | `offset` (>= 0), `limit` (1-10000) | Coordinate grid object |
| `GET` | `/api/coordinate-grid` | `offset`, `limit` | Coordinate grid object |
| `GET` | `/coordinate_grid.json` | `offset`, `limit` | Coordinate grid object |
| `GET` | `/api/temperatures` | `offset`, `limit` | Array of temperatures |
| `GET` | `/api/temperature-data` | `offset`, `limit` | Array of temperatures |
| `GET` | `/api/grid-data` | `offset`, `limit` | `{ "coordinates": {...}, "temperatures": [...] }` |
| `GET` | `/mesh` | `grid_size` (2-100) | Generated mesh preview |

## Coordinate grid format

`/api/coordinates` and `/api/coordinate-grid` return:

```json
{
  "shape": [1722, 3],
  "columns": ["x", "y", "z"],
  "points": [[0.0, 0.0, 0.0]]
}
```

`shape[0]` is adjusted after pagination. `/api/grid-data` wraps the coordinate grid and a corresponding paginated temperature array:

```json
{
  "coordinates": {},
  "temperatures": [300.0]
}
```

The React frontend expects this nested shape and normalizes it to `{...coordinates, temperature: temperatures}` for existing 3D components.

## Error formats

- Unknown query parameters: `400 {"detail":"Unknown query parameters","parameters":[...]}`
- Invalid or out-of-range query parameters: `422 {"detail":"Invalid query parameters","errors":[...]}`
- Missing or invalid generated data: `404 {"detail":"... data is unavailable"}`
