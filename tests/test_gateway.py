"""Gateway API with a fake model backend and a fake VLM (no GPU, no network)."""
import base64
import io
import json

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from xr_u1.serve.gateway import api  # noqa: E402
from xr_u1.serve.gateway.backend_client import BackendResult  # noqa: E402


def _png(w=64, h=48, color=(120, 80, 40)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class FakeBackend:
    url = "fake://backend"

    def __init__(self):
        self.calls = []

    def health(self):
        return True

    def complete(self, prompt, uncond_prompt, images_b64, sampling):
        self.calls.append(dict(prompt=prompt, uncond_prompt=uncond_prompt, n_images=len(images_b64), sampling=sampling))
        n = prompt.count("<|VIS_PLH|>") if "Edit Instruction" in prompt else (3 if "Robot Arm Type" in prompt else 1)
        return BackendResult([Image.new("RGB", (32, 32))] * n, usage={"seconds": 0.1})


class FakeVLM:
    model = "fake-vlm"

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.messages = []

    def chat(self, messages, max_tokens=2048, temperature=0.2):
        self.messages.append(messages)
        content = messages[0]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        if "atomic edits" in text:
            return json.dumps({"edits": [{"type": "remove", "sentence": "Remove the red cup."}]})
        if "four semantic categories" in text:
            return json.dumps({"workspace": "A wooden table.", "objects": "A red cup sits at the center of the workspace.",
                               "lighting": "Soft daylight.", "background": "A white wall."})
        return "A detailed rewritten prompt."


@pytest.fixture
def client(monkeypatch):
    backend, vlm = FakeBackend(), FakeVLM()
    monkeypatch.setattr(api.pipeline, "backend", backend)
    monkeypatch.setattr(api.pipeline, "vlm", vlm)
    monkeypatch.setattr(api.records, "root", None, raising=False)
    c = TestClient(api.app)
    c.backend, c.vlm = backend, vlm
    return c


def test_health(client):
    r = client.get("/health").json()
    assert r["backend_ready"] and r["vlm_enabled"] and r["vlm_model"] == "fake-vlm"


def test_enhance_only_does_not_generate(client):
    r = client.post("/api/enhance", json={"task_type": "t2i", "instruction": "一只猫"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["enhanced"] and body["processed_instruction"] == "A detailed rewritten prompt."
    assert body["input_instruction"] == "一只猫"
    assert client.backend.calls == []


def test_enhance_scene_edit_needs_views(client):
    r = client.post("/api/enhance", json={"task_type": "scene_edit", "instruction": "去掉红杯子"})
    assert r.status_code == 400
    r = client.post("/api/enhance", json={"task_type": "scene_edit", "instruction": "去掉红杯子", "images": [_png()] * 3})
    assert r.status_code == 200, r.text
    assert r.json()["processed_instruction"] == "Remove the red cup."
    assert r.json()["edits"][0]["type"] == "remove"


def test_enhance_scene_gen_structured_is_kept(client):
    scene = "Workspace: A table.\nObjects: A cup.\nLighting: Daylight.\nBackground: A wall."
    r = client.post("/api/enhance", json={"task_type": "scene_gen", "instruction": scene}).json()
    assert not r["enhanced"] and r["input_was_structured"] and client.vlm.messages == []
    r = client.post("/api/enhance", json={"task_type": "scene_gen", "instruction": "桌上一个红杯子"}).json()
    assert r["enhanced"] and r["processed_instruction"].startswith("Workspace: A wooden table.")


def test_enhance_without_vlm_is_503(client, monkeypatch):
    monkeypatch.setattr(api.pipeline, "vlm", FakeVLM(enabled=False))
    assert client.post("/api/enhance", json={"task_type": "t2i", "instruction": "a cat"}).status_code == 503


def test_generate_uses_rewrite_only_when_asked(client):
    r = client.post("/api/generate", json={"task_type": "t2i", "instruction": "a cat", "aspect_ratio": "4:3",
                                           "image_area": 262144, "enhance_prompt": False, "sampling": {"seed": 7}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["prompt_info"]["enhanced"] and body["num_generated_images"] == 1
    call = client.backend.calls[-1]
    assert "USER: a cat ASSISTANT:" in call["prompt"]
    assert call["sampling"]["seed"] == 7 and call["sampling"]["target_height"] == 27
    assert client.vlm.messages == []

    body = client.post("/api/generate", json={"task_type": "t2i", "instruction": "a cat"}).json()
    assert body["prompt_info"]["enhanced"] and "A detailed rewritten prompt." in client.backend.calls[-1]["prompt"]
    assert set(body["timings"]) == {"prompt_sec", "generate_sec"}


def test_generate_scene_edit_and_gen(client):
    body = client.post("/api/generate", json={"task_type": "scene_edit", "instruction": "Remove the red cup.",
                                              "images": [_png()] * 3, "enhance_prompt": False}).json()
    assert body["num_generated_images"] == 3 and body["image_sizes"] == [[64, 48]] * 3
    body = client.post("/api/generate", json={"task_type": "scene_gen", "robot_arm_type": "g2",
                                              "instruction": "a red cup on a table", "enhance_prompt": False}).json()
    assert body["num_generated_images"] == 3 and body["prompt_info"]["robot_arm_type"] == "AgiBot G2"


def test_unknown_sampling_field_rejected(client):
    r = client.post("/api/generate", json={"task_type": "t2i", "instruction": "x", "sampling": {"cfg_decay": "linear"}})
    assert r.status_code == 422


def test_sampling_defaults(client):
    d = client.get("/api/sampling_defaults").json()
    assert set(d) == {"t2i", "x2i", "scene_gen", "scene_edit"} and d["scene_edit"]["guidance_scale"] == 3.0
