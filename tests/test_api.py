"""The API and inference code, with a tiny random model so no download is needed."""

import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import api.main
from api.main import create_app
from freshml.inference import BadPhoto, load_photo
from freshml.models import build_model
from freshml.registry import write_package


def photo_bytes(size=(320, 240), mode="RGB", kind="JPEG", colour=(200, 180, 40), **save) -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, colour).save(buffer, format=kind, **save)
    return buffer.getvalue()


def make_package(tmp_path, threshold, version="t1"):
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    config = {"model": "small_cnn", "dropout": 0.2, "image_size": 64}
    model = build_model("small_cnn")
    torch.save({"model": model.state_dict(), "config": config}, run / "best.pt")
    write_package(run, tmp_path / "models", version, {
        "model": "small_cnn", "image_size": 64, "temperature": 1.5,
        "uncertain_threshold": threshold, "track_record": None,
    })
    return tmp_path / "models"


def client_for(tmp_path, models_dir):
    return TestClient(create_app(models_dir, tmp_path / "reports", tmp_path / "web"))


def post(client, data, name="photo.jpg"):
    return client.post("/predict", files={"file": (name, data, "image/jpeg")})


def test_predict_returns_stage_shelf_life_and_images(tmp_path):
    client = client_for(tmp_path, make_package(tmp_path, threshold=0.0))
    body = post(client, photo_bytes()).json()
    assert body["status"] == "ok"
    assert body["model_version"] == "t1"
    probabilities = body["freshness"]["probabilities"]
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert body["freshness"]["label"] == max(probabilities, key=probabilities.get)
    assert body["shelf_life"] is not None
    assert body["images"]["gradcam"].startswith("data:image/jpeg;base64,")


@pytest.mark.parametrize("threshold", [1.01, None])
def test_uncertain_answers_give_no_shelf_life(tmp_path, threshold):
    client = client_for(tmp_path, make_package(tmp_path, threshold))
    body = post(client, photo_bytes()).json()
    assert body["status"] == "uncertain"
    assert body["shelf_life"] is None


def test_bad_uploads_are_rejected(tmp_path, monkeypatch):
    client = client_for(tmp_path, make_package(tmp_path, threshold=0.5))
    assert post(client, b"not an image").status_code == 415
    assert post(client, photo_bytes(kind="BMP")).status_code == 415
    assert post(client, photo_bytes(size=(10, 200))).status_code == 415
    monkeypatch.setattr(api.main, "MAX_UPLOAD_BYTES", 100)
    assert post(client, photo_bytes()).status_code == 413


def test_no_model_installed(tmp_path):
    client = client_for(tmp_path, tmp_path / "empty")
    assert client.get("/health").json() == {"status": "ok", "model_version": None}
    assert post(client, photo_bytes()).status_code == 503
    assert client.get("/metrics").status_code == 404


def test_models_lists_packages_and_marks_the_active_one(tmp_path):
    models_dir = make_package(tmp_path, 0.5, "a")
    make_package(tmp_path, 0.5, "b")
    client = TestClient(create_app(models_dir, tmp_path, tmp_path / "web", version="a"))
    listed = {m["version"]: m["active"] for m in client.get("/models").json()["models"]}
    assert listed == {"a": True, "b": False}


def test_package_versions_are_checked(tmp_path):
    make_package(tmp_path, 0.5, "v1")
    with pytest.raises(FileExistsError):
        make_package(tmp_path, 0.5, "v1")
    with pytest.raises(ValueError):
        make_package(tmp_path, 0.5, "../escape")


def test_phone_rotation_tag_is_applied():
    exif = Image.Exif()
    exif[274] = 6  # orientation: rotate 90 degrees to display
    assert load_photo(photo_bytes(size=(320, 240), exif=exif)).size == (240, 320)


def test_transparent_areas_become_white():
    image = load_photo(photo_bytes(mode="RGBA", kind="PNG", colour=(0, 0, 0, 0)))
    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (255, 255, 255)


def test_text_is_not_a_photo():
    with pytest.raises(BadPhoto):
        load_photo(b"hello")
