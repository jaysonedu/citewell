import json

from fastapi.testclient import TestClient

from citewell.api import app
from citewell.cli import main
from citewell.settings import load_settings, save_settings

client = TestClient(app)


def test_settings_round_trip(tmp_path) -> None:
    path = tmp_path / "settings.json"
    assert load_settings(path)["mode"] == "hybrid"
    saved = save_settings({"k": 6, "mode": "bm25", "max_per_doc": 3, "rerank": True}, path)
    assert saved["k"] == 6
    assert load_settings(path)["rerank"] is True


def test_settings_api(tmp_path, monkeypatch) -> None:
    path = tmp_path / "settings.json"
    monkeypatch.setattr("citewell.api.default_settings_path", lambda: path)
    current = client.get("/settings")
    assert current.status_code == 200
    assert current.json()["k"] == 4
    updated = client.put(
        "/settings",
        json={"k": 5, "mode": "dense", "max_per_doc": 1, "rerank": False},
    )
    assert updated.status_code == 200
    assert updated.json()["mode"] == "dense"
    assert client.get("/settings").json()["max_per_doc"] == 1
    bad = client.put(
        "/settings",
        json={"k": 5, "mode": "keyword", "max_per_doc": 1, "rerank": False},
    )
    assert bad.status_code == 400


def test_settings_cli(tmp_path, capsys) -> None:
    path = tmp_path / "settings.json"
    assert main(["settings", "--settings", str(path), "--k", "7", "--mode", "bm25", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["k"] == 7
    assert payload["mode"] == "bm25"
    assert load_settings(path)["k"] == 7


def test_reading_room_exposes_settings_form() -> None:
    html = client.get("/").text
    assert 'id="settings-form"' in html
    script = client.get("/static/app.js").text
    assert "/settings" in script
    assert "max_per_doc" in script
