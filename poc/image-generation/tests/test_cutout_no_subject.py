"""A picture Vision finds no subject in is not a helper outage (api #167).

On the beta, three prompted cutouts in a row answered 503 while /stylize and
/describe answered 200: Apple Vision found no foreground in the photos, the
helper said so ({"ok":false,"error":"no foreground instances"}), and every
ok:false reply became VisionMatteUnavailable and then a 503 -- which the app
shows as "the image provider's quota is used up".

These pin the split between the two:

- the helper answered, about this picture (no subject, could not load it,
  an unsupported pixel format): a prompted cutout falls back to the detectors
  and SAM on the original photo; a plain cutout answers 422; a generated
  sticker comes back with its background on, flagged in `unmatted`;
- the helper is down (did not start, died, timed out, or failed on its own
  side): 503, exactly as before.

They drive the real vision_matte.remove_background through FakeHelper, so the
classification of the helper's reply is under test too. The detectors, SAM
and the image model are faked; nothing here loads a model.
"""

from __future__ import annotations

import base64
import io
import os
from unittest import mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import config
import main
from cutout import vision_matte
from fake_accounts import FakeAccounts
from tests.test_vision_matte import FakeHelper

os.environ["BETA_TOKENS"] = "test-token"

BETA = {"Authorization": "Bearer test-token"}
PROMPT = "the red mug"
VISION_MODE = "hybrid_sam_prebg_vision"

NO_SUBJECT = '{"ok":false,"error":"no foreground instances"}\n'
CANNOT_LOAD = '{"ok":false,"error":"cannot load /tmp/x/in.png"}\n'
PIXEL_FORMAT = '{"ok":false,"error":"unsupported cutout pixel format"}\n'
# The helper is up but failed on its own side (its temp output), not on the
# picture: still an outage.
CANNOT_WRITE = '{"ok":false,"error":"cannot write PNG at /tmp/x/out.png"}\n'


def _photo(size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (128, 128, 128)).save(buf, format="PNG")
    return buf.getvalue()


def _mask(size=(64, 48)) -> bytes:
    img = Image.new("L", size, 0)
    img.paste(255, (16, 12, 48, 36))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class Detectors:
    """GroundingDINO, the Gemini box and SAM, faked. Records what each saw."""

    def __init__(self, found: bool):
        self.found = found
        self.dino_images: list[bytes] = []
        self.gemini_images: list[bytes] = []
        self.sam_calls = 0

    def dino(self, image_bytes, prompt, threshold):
        self.dino_images.append(image_bytes)
        return [((100.0, 100.0, 900.0, 900.0), 0.9)] if self.found else []

    def gemini(self, image_bytes, prompt, model):
        self.gemini_images.append(image_bytes)
        return (120.0, 110.0, 880.0, 890.0) if self.found else None

    def sam(self, image_bytes, bbox_pixels):
        self.sam_calls += 1
        return _mask(Image.open(io.BytesIO(image_bytes)).size)

    def install(self, monkeypatch):
        monkeypatch.setattr(main.grounding_dino, "detect_all_boxes", self.dino)
        monkeypatch.setattr(main.bbox_detector, "detect_bbox", self.gemini)
        monkeypatch.setattr(main.sam_segmenter, "segment_with_bbox", self.sam)


@pytest.fixture
def http(monkeypatch):
    import beta_auth

    beta_auth._limiter._hits.clear()
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.delenv("ACCEPT_BETA_TOKENS", raising=False)
    monkeypatch.delenv("METER_BETA_TOKENS", raising=False)
    FakeAccounts().install(monkeypatch)
    monkeypatch.setattr(config, "DEFAULT_PROMPT_CUTOUT_MODE", VISION_MODE)
    monkeypatch.setattr(config, "DEFAULT_AUTO_CUTOUT_MODE", "vision")
    monkeypatch.setattr(config, "DEFAULT_STICKER_MATTE", "vision")
    monkeypatch.setattr(config, "REMOVE_BG", True)
    monkeypatch.setattr(config, "REMBG_ERODE_RADIUS", 0)
    vision_matte._reset()
    yield TestClient(main.app)
    vision_matte._reset()


def _helper_replies(monkeypatch, reply: str) -> FakeHelper:
    helper = FakeHelper(reply=reply)
    monkeypatch.setattr(vision_matte, "_helper", lambda: helper)
    return helper


def _helper_down(monkeypatch, how: str) -> None:
    """The three outages the issue names, plus a failure on the helper's side."""
    if how == "did not start":
        # The real _start, refusing: never spawns anything.
        monkeypatch.setattr(vision_matte, "available", lambda: False)
    elif how == "died":
        _helper_replies(monkeypatch, "")                  # EOF mid-request
    elif how == "timed out":
        helper = FakeHelper(hang=True)
        monkeypatch.setattr(vision_matte, "_helper", lambda: helper)
        monkeypatch.setattr(config, "VISION_MATTE_TIMEOUT", 0.05)
    elif how == "failed on its side":
        _helper_replies(monkeypatch, CANNOT_WRITE)
    else:
        raise AssertionError(how)


HELPER_DOWN = ["did not start", "died", "timed out", "failed on its side"]


def _cutout(http, prompt: str = PROMPT, photo: bytes | None = None):
    params = {"prompt": prompt} if prompt else {}
    return http.post("/cutout", params=params,
                     files={"file": ("a.png", photo or _photo(), "image/png")},
                     headers=BETA)


def _lines(out: str, prefix: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(prefix)]


# -- the prompted cutout ------------------------------------------------------


@pytest.mark.parametrize("reply, reason", [
    (NO_SUBJECT, "no_subject"),
    (CANNOT_LOAD, "cannot_load"),
    (PIXEL_FORMAT, "unsupported_pixel_format"),
])
def test_prompted_cutout_falls_back_to_the_detectors_on_the_original_photo(
        http, monkeypatch, capsys, reply, reason):
    _helper_replies(monkeypatch, reply)
    detectors = Detectors(found=True)
    detectors.install(monkeypatch)
    photo = _photo()

    r = _cutout(http, photo=photo)

    assert r.status_code == 200, r.text
    body = r.json()
    # What actually ran, as a mode name a caller could ask for, and why.
    assert body["mode_used"] == "hybrid_sam_union"
    assert body["fallback"] == {"from": VISION_MODE, "reason": reason}
    # The original photo, not a flattened matte, and no matte to clip to.
    assert detectors.dino_images == [photo]
    assert detectors.gemini_images == [photo]
    assert detectors.sam_calls == 1
    assert "prebg" not in body and "matte_bbox" not in body
    assert "flatten" not in body["timings"]
    assert "vision_matte" in body["timings"], "the matte that was tried still shows"
    cut = Image.open(io.BytesIO(base64.b64decode(body["image"])))
    assert cut.mode == "RGBA"

    out = capsys.readouterr().out
    [line] = _lines(out, "[cutout] fallback")
    assert f"mode={VISION_MODE}" in line and "to=hybrid_sam_union" in line
    assert f"reason={reason}" in line and "elapsed_ms=" in line
    assert PROMPT not in out, "prompts are user content and stay out of the log"


def test_prompted_cutout_with_no_subject_and_nothing_found_is_404(
        http, monkeypatch, capsys):
    _helper_replies(monkeypatch, NO_SUBJECT)
    detectors = Detectors(found=False)
    detectors.install(monkeypatch)

    r = _cutout(http)

    assert r.status_code == 404, r.text
    assert "not found" in r.json()["detail"]
    assert detectors.sam_calls == 0

    out = capsys.readouterr().out
    assert len(_lines(out, "[cutout] fallback")) == 1
    [line] = _lines(out, "[cutout] failed")
    assert "mode=hybrid_sam_union" in line and f"fallback_from={VISION_MODE}" in line
    assert "status=404" in line and "reason=not_found" in line
    assert "elapsed_ms=" in line
    assert PROMPT not in out


@pytest.mark.parametrize("how", HELPER_DOWN)
def test_prompted_cutout_with_the_helper_down_is_still_503(
        http, monkeypatch, capsys, how):
    _helper_down(monkeypatch, how)
    detectors = Detectors(found=True)
    detectors.install(monkeypatch)

    r = _cutout(http)

    assert r.status_code == 503, r.text
    assert "vision matte" in r.json()["detail"]
    assert detectors.dino_images == [], "an outage is not a cue to fall back"

    out = capsys.readouterr().out
    assert _lines(out, "[cutout] fallback") == []
    [line] = _lines(out, "[cutout] failed")
    assert f"mode={VISION_MODE}" in line and "status=503" in line
    assert "reason=helper_unavailable" in line and "elapsed_ms=" in line
    assert PROMPT not in out


def test_the_fallback_mode_is_the_registered_detectors_and_sam_mode():
    assert main.PROMPT_CUTOUT_MODES[main.NO_MATTE_FALLBACK_MODE] is main._cutout_via_hybrid_sam


# -- the plain cutout (no prompt) ---------------------------------------------


def test_plain_cutout_with_no_subject_is_422_not_503(http, monkeypatch, capsys):
    _helper_replies(monkeypatch, NO_SUBJECT)

    r = _cutout(http, prompt="")

    assert r.status_code == 422, r.text
    detail = r.json()["detail"]
    assert "quota" not in detail and "busy" not in detail
    assert "stands out" in detail and "name what to cut out" in detail

    [line] = _lines(capsys.readouterr().out, "[cutout] failed")
    assert "mode=vision" in line and "status=422" in line
    assert "reason=no_subject" in line and "elapsed_ms=" in line


@pytest.mark.parametrize("reply", [CANNOT_LOAD, PIXEL_FORMAT])
def test_plain_cutout_of_a_picture_vision_cannot_use_is_422(http, monkeypatch, reply):
    _helper_replies(monkeypatch, reply)

    r = _cutout(http, prompt="")

    assert r.status_code == 422, r.text
    assert r.json()["detail"] == main.UNCUTTABLE_DETAIL


@pytest.mark.parametrize("how", HELPER_DOWN)
def test_plain_cutout_with_the_helper_down_is_still_503(http, monkeypatch, capsys, how):
    _helper_down(monkeypatch, how)

    r = _cutout(http, prompt="")

    assert r.status_code == 503, r.text
    assert "vision matte" in r.json()["detail"]
    [line] = _lines(capsys.readouterr().out, "[cutout] failed")
    assert "mode=vision" in line and "status=503" in line
    assert "reason=helper_unavailable" in line


# -- the generated sticker (/generate) ----------------------------------------


def _generate_sticker(http, monkeypatch, raw: bytes):
    monkeypatch.setattr(main, "_call_model",
                        lambda prompt, ratio, model, reprompt=None: [raw])
    return http.post("/generate", headers=BETA,
                     json={"command": "sticker", "prompt": "a cat", "expand": False})


def test_sticker_with_no_subject_comes_back_unmatted_not_503(http, monkeypatch, capsys):
    """The picture is generated and paid for; Vision finding no subject in it
    is not worth discarding it over. Same policy as the app's own on-device
    pass (ImageStudio.generateStickers): keep it, background and all, and say
    which ones in `unmatted`."""
    _helper_replies(monkeypatch, NO_SUBJECT)
    raw = _photo()

    r = _generate_sticker(http, monkeypatch, raw)

    assert r.status_code == 200, r.text
    body = r.json()
    assert base64.b64decode(body["images"][0]) == raw
    assert body["unmatted"] == [0]
    assert body["matte_used"] == "vision"

    [line] = _lines(capsys.readouterr().out, "[generate] matte fallback")
    assert "mode=vision" in line and "reason=no_subject" in line
    assert "kept=unmatted" in line and "matte_ms=" in line
    assert "a cat" not in line


@pytest.mark.parametrize("how", HELPER_DOWN)
def test_sticker_with_the_helper_down_is_still_503(http, monkeypatch, capsys, how):
    _helper_down(monkeypatch, how)

    r = _generate_sticker(http, monkeypatch, _photo())

    assert r.status_code == 503, r.text
    assert "vision matte" in r.json()["detail"]
    [line] = _lines(capsys.readouterr().out, "[generate] matte failed")
    assert "mode=vision" in line and "status=503" in line
    assert "reason=helper_unavailable" in line and "matte_ms=" in line
