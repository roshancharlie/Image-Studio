"""Offline tests: a stand-in session and local files replace the real models."""

import hashlib
import io
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import image_studio as ims
from image_studio import background, models
from image_studio.image import load


SUBJECT = {"light": 1, "heavy": 20}  # ISNet returns probabilities, BiRefNet returns logits
NOTHING = {"light": 0, "heavy": -20}


def fake_model(monkeypatch, output):
    """Make every model return `output`, a 1024x1024 array."""
    fake = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="input", shape=[1, 3, 1024, 1024])],
        run=lambda outputs, inputs: [output[None, None].astype(np.float32)],
    )
    asked = []
    monkeypatch.setattr(background, "session", lambda name, device: asked.append((name, device)) or fake)
    return asked


@pytest.mark.parametrize("quality", ["light", "heavy"])
def test_mask_lands_in_the_right_place_on_non_square_images(monkeypatch, quality):
    output = np.full((1024, 1024), NOTHING[quality])
    output[:256, :512] = SUBJECT[quality]  # left half, top quarter
    fake_model(monkeypatch, output)

    result = ims.remove_background(Image.new("RGB", (600, 400), "red"), quality=quality)

    assert (result.mode, result.size) == ("RGBA", (600, 400))
    alpha = np.array(result.getchannel("A")) > 127
    expected = np.zeros((400, 600), bool)
    expected[:100, :300] = True
    assert (alpha == expected).mean() > 0.99


@pytest.mark.parametrize("quality", ["light", "heavy"])
@pytest.mark.parametrize("value, alpha", [(SUBJECT, 255), (NOTHING, 0)])
def test_flat_mask_is_kept_as_is(monkeypatch, quality, value, alpha):
    fake_model(monkeypatch, np.full((1024, 1024), value[quality]))
    result = ims.remove_background(Image.new("RGB", (30, 20)), quality=quality)
    assert result.getchannel("A").getextrema() == (alpha, alpha)


def test_background_colour(monkeypatch):
    fake_model(monkeypatch, np.zeros((1024, 1024)))
    result = ims.remove_background(Image.new("RGB", (30, 20), "red"), background="#00ff00")
    assert (result.mode, result.getpixel((5, 5))) == ("RGB", (0, 255, 0))


def test_a_cutout_does_not_keep_the_background(monkeypatch):
    output = np.zeros((1024, 1024))
    output[:, 512:] = 1  # the right half is the subject
    fake_model(monkeypatch, output)
    result = ims.remove_background(Image.new("RGB", (40, 20), (200, 100, 50)))
    assert result.getpixel((5, 5)) == (0, 0, 0, 0)
    assert result.getpixel((35, 5)) == (200, 100, 50, 255)


def test_transparent_pixels_stay_transparent(monkeypatch):
    fake_model(monkeypatch, np.ones((1024, 1024)))
    result = ims.remove_background(Image.new("RGBA", (30, 20), (255, 0, 0, 0)))
    assert result.getchannel("A").getextrema() == (0, 0)


@pytest.mark.parametrize(
    "options, model",
    [
        ({"quality": "heavy"}, ("birefnet-lite", "auto")),
        ({"quality": "heavy", "half": True}, ("birefnet-lite-fp16", "auto")),
        ({"quality": "heavy", "device": "cpu"}, ("birefnet-lite", "cpu")),
        ({"device": "cpu"}, ("isnet", "cpu")),
    ],
)
def test_device_and_half_pick_the_model(monkeypatch, options, model):
    asked = fake_model(monkeypatch, np.zeros((1024, 1024)))
    ims.remove_background(Image.new("RGB", (8, 8)), **options)
    assert asked == [model]


@pytest.mark.parametrize("options", [{"half": True}, {"device": "gpu"}])
def test_wrong_device_or_half_is_refused(monkeypatch, options):
    fake_model(monkeypatch, np.zeros((1024, 1024)))
    with pytest.raises(ValueError):
        ims.remove_background(Image.new("RGB", (8, 8)), **options)


def test_16_bit_input_is_not_clipped_to_white(monkeypatch):
    fake_model(monkeypatch, np.ones((1024, 1024)))
    result = ims.remove_background(Image.fromarray(np.full((20, 30), 32768, np.uint16)))
    assert result.getpixel((5, 5)) == (128, 128, 128, 255)


def test_unknown_quality():
    with pytest.raises(ValueError, match="light"):
        ims.remove_background(Image.new("RGB", (4, 4)), quality="medium")


def test_load_accepts_every_input_type(tmp_path):
    original = Image.new("RGB", (30, 20), "red")
    path = tmp_path / "a.png"
    original.save(path)
    for source in (path, str(path), path.read_bytes(), original, np.array(original)):
        image = load(source)
        assert (image.size, image.getpixel((0, 0))) == ((30, 20), (255, 0, 0))
    path.unlink()  # fails on Windows if load() left the file open


@pytest.mark.parametrize(
    "brands, heic",
    [
        (b"heic\0\0\0\0mif1heic", True),
        (b"mif1\0\0\0\0mif1heic", True),
        (b"mif1\0\0\0\0mif1avif", False),
    ],
)
def test_a_heic_photo_is_named_whatever_its_extension(tmp_path, brands, heic):
    data = (8 + len(brands)).to_bytes(4) + b"ftyp" + brands + bytes(100)
    (tmp_path / "IMG_1.jpg").write_bytes(data)
    for source in (data, tmp_path / "IMG_1.jpg"):
        with pytest.raises(OSError) as refused:
            load(source)
        assert ("HEIC" in str(refused.value)) == heic
    assert "IMG_1.jpg" in str(refused.value)


def test_load_applies_exif_rotation():
    exif = Image.Exif()
    exif[274] = 6  # camera held sideways
    buffer = io.BytesIO()
    Image.new("RGB", (30, 20)).save(buffer, "JPEG", exif=exif)
    assert load(buffer.getvalue()).size == (20, 30)


@pytest.fixture
def model_server(monkeypatch, tmp_path):
    """Serve `server.body` as the model "test". Each response stops after `server.limit` bytes."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            server.requests += 1
            if server.body is None:
                return self.send_error(404)
            start = int(self.headers["Range"][6:-1]) if server.ranges else 0
            if start == len(server.body):
                return self.send_error(416)
            self.send_response(206 if server.ranges else 200)
            self.send_header("Content-Length", str(len(server.body) - start))
            self.end_headers()
            self.wfile.write(server.body[start : start + server.limit])

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.body, server.limit, server.ranges, server.requests = b"x" * 5000, 10**6, True, 0
    monkeypatch.setattr(models, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(models.time, "sleep", lambda seconds: None)
    monkeypatch.setitem(
        models.MODELS,
        "test",
        {
            "url": f"http://127.0.0.1:{server.server_port}/",
            "sha256": hashlib.sha256(server.body).hexdigest(),
            "licence": "MIT",
        },
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_download_resumes_after_dropped_connections(model_server):
    model_server.limit = 700  # 8 responses needed, more than the 5 tries allowed without progress
    assert models.fetch("test").read_bytes() == model_server.body
    assert model_server.requests == 8
    models.fetch("test")
    assert model_server.requests == 8  # served from the cache


LOCKED = {"X-Error-Code": "GatedRepo"}  # how Hugging Face marks a model that needs a login


@pytest.mark.parametrize(
    "host, token, works",
    [
        ("huggingface.co", "right", True),
        ("huggingface.co", "wrong", False),
        ("huggingface.co", "", False),
        ("example.com", "right", False),
    ],
)
def test_only_hugging_face_gets_the_token_and_only_when_it_asks(monkeypatch, tmp_path, host, token, works):
    sent = []

    def urlopen(request, timeout):
        sent.append(request.unredirected_hdrs.get("Authorization"))
        assert "Authorization" not in request.headers  # those would follow a redirect to another server
        if sent[-1] != "Bearer right":
            raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", LOCKED, None)
        body = io.BytesIO(b"model")
        body.status, body.length = 206, 5
        return body

    monkeypatch.setattr(models.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("HF_TOKEN", token)
    monkeypatch.setenv("HF_HOME", str(tmp_path))  # no saved login there
    file = io.BytesIO()
    if works:
        models._download(f"https://{host}/me/model/resolve/1/a.onnx", file)
        assert file.getvalue() == b"model" and sent == [None, "Bearer right"]
    else:
        error = PermissionError if host == "huggingface.co" else urllib.error.HTTPError
        with pytest.raises(error, match="https://huggingface.co/me/model," if error is PermissionError else "401"):
            models._download(f"https://{host}/me/model/resolve/1/a.onnx", file)
        assert sent == ([None, "Bearer wrong"] if token == "wrong" else [None])


def test_a_deleted_model_does_not_ask_for_a_login(monkeypatch):
    sent = []

    def urlopen(request, timeout):
        sent.append(request.unredirected_hdrs.get("Authorization"))
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(models.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("HF_TOKEN", "right")
    with pytest.raises(urllib.error.HTTPError):
        models._download("https://huggingface.co/me/deleted/resolve/1/a.onnx", io.BytesIO())
    assert sent == [None]


def test_a_research_only_model_says_so_in_the_log_and_the_error(monkeypatch, tmp_path, caplog):
    def urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", LOCKED, None)

    monkeypatch.setattr(models.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(models, "CACHE", tmp_path)
    monkeypatch.setattr(models, "_hugging_face_token", lambda: None)
    with pytest.raises(PermissionError, match="licence of adaface is non-commercial research only"):
        models.fetch("adaface")
    assert "research only" in caplog.text


def test_the_saved_hugging_face_login_is_found(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert models._hugging_face_token() is None
    (tmp_path / "token").write_text("saved\n")
    assert models._hugging_face_token() == "saved"


def test_download_works_without_range_support(model_server):
    model_server.ranges = False
    assert models.fetch("test").read_bytes() == model_server.body


@pytest.mark.parametrize("received", [3000, 5000])  # 5000 is everything: stopped just before the check
def test_interrupted_download_continues_on_the_next_call(model_server, monkeypatch, received):
    original = model_server.body

    def interrupted(url, file, limits):
        file.write(original[:received])
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(models, "_download", interrupted)
        models.fetch("test")
    assert not list(models.CACHE.glob("*.onnx"))

    assert models.fetch("test").read_bytes() == original
    assert model_server.requests == 1  # only what was missing
    assert len(list(models.CACHE.iterdir())) == 1


@pytest.mark.parametrize(
    "body, limit, error, requests",
    [
        (b"y" * 5000, 10**6, "corrupt", 1),
        (b"x" * 5000, 0, "Could not download", 5),
        (None, 0, "404", 1),
    ],
)
def test_failed_download_is_never_used_and_can_be_retried(model_server, body, limit, error, requests):
    good = model_server.body
    model_server.body, model_server.limit = body, limit
    with pytest.raises(OSError, match=error):
        models.fetch("test")
    assert model_server.requests == requests
    assert not list(models.CACHE.glob("*.onnx"))

    model_server.body, model_server.limit = good, 10**6
    assert models.fetch("test").read_bytes() == good


def test_missing_runtime_names_the_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    models.session.cache_clear()
    with pytest.raises(ImportError, match="pip install onnxruntime"):
        models.session("birefnet-lite")


@pytest.mark.parametrize(
    "gpu_runtime, both, fix",
    [
        (False, False, r"pip uninstall -y onnxruntime, then"),
        (True, True, r"onnxruntime-gpu, then"),
        (True, False, r"update the NVIDIA driver"),
    ],
)
def test_unused_gpu_names_the_fix(monkeypatch, caplog, gpu_runtime, both, fix):
    monkeypatch.setattr(models, "_nvidia_gpu", lambda: True)
    runtime = "onnxruntime-gpu" if gpu_runtime else "onnxruntime"
    monkeypatch.setattr(models, "_installed", lambda package: both or package == runtime)
    models._explain_unused_gpu.cache_clear()
    models._explain_unused_gpu(gpu_runtime)
    models._explain_unused_gpu(gpu_runtime)
    assert len(caplog.records) == 1 and caplog.records[0].getMessage().count(fix.replace("\\", "")) == 1


def test_no_gpu_no_warning(monkeypatch, caplog):
    monkeypatch.setattr(models, "_nvidia_gpu", lambda: False)
    models._explain_unused_gpu.cache_clear()
    models._explain_unused_gpu(False)
    assert not caplog.records


def test_gpu_that_cannot_start_falls_back_to_cpu(caplog):
    def fail(*args):
        raise RuntimeError("CUDA Provider not available")

    fake = SimpleNamespace(
        preload_dlls=lambda: None,
        OrtMemoryInfo=lambda *args: None,
        OrtArenaCfg=lambda cfg: None,
        OrtAllocatorType=SimpleNamespace(ORT_ARENA_ALLOCATOR=0),
        OrtMemType=SimpleNamespace(DEFAULT=0),
        create_and_register_allocator_v2=fail,
    )
    assert models._share_gpu_memory.__wrapped__(fake) is False
    assert "CUDA Provider not available" in caplog.text


@pytest.mark.parametrize("text", ["SUMMER SALE\n50% OFF", "Shop the new collection", "Ag"])
@pytest.mark.parametrize("box", [(972, 78), (990, 108), (300, 100), (1140, 45)])
def test_text_image_fits_its_box(text, box):
    from image_studio.image import text_image

    for outline in ("black", None):
        width, height = text_image(text, box, None, outline=outline).size
        assert width <= box[0] and height <= box[1] and (width >= 0.9 * box[0] or height >= 0.9 * box[1])


def test_text_image_refuses_scripts_it_would_draw_wrong(monkeypatch):
    from PIL import features

    from image_studio.image import text_image

    monkeypatch.setattr(features, "check", lambda name: False)
    with pytest.raises(ValueError, match="raqm"):
        text_image("\u0928\u0908 \u0915\u093f\u0924\u093e\u092c", (300, 100), None)
    assert text_image("SALE", (300, 100), None).size[0] > 0
