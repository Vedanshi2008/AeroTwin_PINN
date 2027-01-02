from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_grid_data_format():
    response = client.get("/api/grid-data")

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["coordinates"], dict)
    assert isinstance(data["temperatures"], list)
    assert data["coordinates"]["points"]


def test_grid_data_pagination():
    response = client.get("/api/grid-data", params={"offset": 2, "limit": 5})

    assert response.status_code == 200
    data = response.json()
    assert len(data["coordinates"]["points"]) == 5
    assert len(data["temperatures"]) == 5
    assert data["coordinates"]["shape"][0] == 5


def test_unknown_query_parameter():
    response = client.get("/api/coordinates", params={"foo": "bar"})

    assert response.status_code == 400
    assert response.json()["parameters"] == ["foo"]


def test_invalid_limit():
    response = client.get("/api/coordinates", params={"limit": 0})

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid query parameters"


def test_main_health_reports_prediction_grid_availability():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["grid_available"] is True
    assert response.json()["grid_version"]


def test_prediction_metadata_describes_grid_axes_and_units():
    response = client.get("/api/metadata")

    assert response.status_code == 200
    metadata = response.json()
    assert metadata["grid_shape"] == [21, 31, 51]
    assert metadata["array_dimension_order"] == ["time", "y", "x"]
    assert metadata["temperature_unit"] == "Kelvin"
    assert len(metadata["time_coordinates_s"]) == 21
    assert metadata["grid_version"]


def test_temperature_endpoint_returns_the_requested_grid_slice():
    baseline = client.get("/api/temperature", params={"time_s": 0})
    response = client.get("/api/temperature", params={"time_s": 5})

    assert baseline.status_code == 200
    assert response.status_code == 200
    result = response.json()
    assert result["time_s"] == 5.0
    assert result["shape"] == [31, 51]
    assert len(result["temperature_K"]) == 31
    assert all(len(row) == 51 for row in result["temperature_K"])
    assert result["grid_version"]
    assert result["temperature_K"] != baseline.json()["temperature_K"]


def test_temperature_endpoint_accepts_all_21_grid_times():
    response = client.get("/api/temperature", params={"time_s": 0.5})

    assert response.status_code == 200
    assert response.json()["time_s"] == 0.5


def test_point_prediction_endpoint_returns_a_single_kelvin_value():
    response = client.get(
        "/predict/point",
        params={"x_m": 0.05, "y_m": 0.03, "time_s": 5.0},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["x_m"] == 0.05
    assert result["y_m"] == 0.03
    assert result["time_s"] == 5.0
    assert result["temperature_unit"] == "Kelvin"
    assert isinstance(result["temperature_K"], float)


def test_point_prediction_endpoint_rejects_coordinates_outside_model_domain():
    response = client.get(
        "/predict/point",
        params={"x_m": 0.11, "y_m": 0.03, "time_s": 5.0},
    )

    assert response.status_code == 422


def test_temperature_grid_endpoint_returns_all_saved_2d_slices():
    response = client.get("/api/temperature-grid")

    assert response.status_code == 200
    result = response.json()
    assert result["grid_shape"] == [21, 31, 51]
    assert len(result["temperature_grid_K"]) == 21
    assert result["temperature_grid_K"][0] != result["temperature_grid_K"][-1]
    assert result["temperature_grid_K"][0][0][0] == client.get(
        "/api/temperature",
        params={"time_s": 0},
    ).json()["temperature_K"][0][0]


def test_synthetic_volume_grid_has_a_varying_depth_axis_and_keeps_2d_boundaries():
    response = client.get("/api/temperature-volume-grid")

    assert response.status_code == 200
    result = response.json()
    volume = result["temperature_volume_K"]
    assert result["grid_shape"] == [21, 17, 31, 51]
    assert result["array_dimension_order"] == ["time", "z", "y", "x"]
    assert result["is_synthetic"] is True
    assert result["data_source"] == "synthetic 3D extension of the saved 2D PINN grid"
    assert result["synthetic_parameters"]["depth_points"] == 17
    boundary_difference = max(
        abs(first - last)
        for first_row, last_row in zip(volume[0][0], volume[0][-1])
        for first, last in zip(first_row, last_row)
    )
    assert boundary_difference < 1e-4
    initial_depth_offset = volume[0][8][0][0] - volume[0][0][0][0]
    final_depth_offset = volume[20][8][0][0] - volume[20][0][0][0]
    assert initial_depth_offset > final_depth_offset


def test_model_info_discloses_synthetic_2d_scope_and_limitations():
    response = client.get("/api/model-info")

    assert response.status_code == 200
    info = response.json()
    assert info["model_dimension"] == 2
    assert info["training_data"] == "synthetic benchmark"
    assert any("not a 3D engine solver" in item for item in info["limitations"])
