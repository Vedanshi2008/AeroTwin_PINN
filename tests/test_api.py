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
