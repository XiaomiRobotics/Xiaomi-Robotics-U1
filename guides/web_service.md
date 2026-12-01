# Web service

The service has two processes:
- **Model backend** (GPU): exposes `POST /v1/completions`.
- **Gateway** (CPU): builds the prompts, serves the browser UI with 3D robot-arm pose editing, and
  exposes `/api/generate`, the asynchronous `/api/jobs`, and `/api/enhance` (prompt rewriting only).

```bash
pip install -e ".[serve]"            # plus ".[vllm]" and `xr-u1-vllm-patch` once for --engine vllm

# backend on :18000 — vLLM (continuous batching) or transformers, for AR or ScanAR checkpoints
xr-u1-serve --model Xiaomi-Robotics-U1-ScanAR --vision-tokenizer BAAI/Emu3.5-VisionTokenizer --engine vllm
xr-u1-serve --model Xiaomi-Robotics-U1 --vision-tokenizer BAAI/Emu3.5-VisionTokenizer --engine hf

# gateway + UI on http://127.0.0.1:8000 (use --host 0.0.0.0 to serve other machines)
U1_BACKEND_URL=http://127.0.0.1:18000 xr-u1-gateway --port 8000
python scripts/smoke_test.py --views examples/assets/g1_white_table_{head,left,right}.jpg
```

For ScanAR checkpoints the backend always uses the settings ScanAR was evaluated with (CFG 3,
temperature 0.7, top-k 5120); only `max_tokens` and `seed` from a request take effect.

## Prompt rewriting with an LLM (optional)

Any OpenAI-compatible chat endpoint (`/v1/chat/completions`) can rewrite instructions into the forms
the model was trained on. A vision-language model is recommended, because the edit rewrite looks at the
input views. Configure it on the gateway:

```bash
export VLM_URL=https://api.example.com      # base URL; /v1/chat/completions is appended
export VLM_MODEL=qwen3-vl-plus              # model name sent in the request
export VLM_API_KEY=sk-...                   # optional, sent as a Bearer token
xr-u1-gateway --host 0.0.0.0 --port 8000
```

| Variable | Default | Description |
|---|---|---|
| `VLM_URL` | empty (rewriting off) | Base URL of the endpoint, **without** `/v1`: the gateway always appends `/v1/chat/completions`, so `https://api.example.com/v1` would call `/v1/v1/chat/completions`. |
| `VLM_MODEL` | empty | Model name sent in the request. Set it together with `VLM_URL`; most servers reject an empty model. |
| `VLM_API_KEY` | empty | Sent as `Authorization: Bearer <key>` when set. |
| `VLM_TIMEOUT` | `300` | Timeout of one VLM call, in seconds. |
| `VLM_MAX_RETRIES` | `3` | Attempts per call, with exponential backoff (2 s, 4 s, ... up to 30 s). Any failure is retried: network errors, HTTP errors and empty replies. |

The gateway reads these from the process environment only; it does not load a `.env` file. To keep
them in one, export it in the shell that starts the gateway (`set -a; source .env; set +a`) and keep
the file out of version control.

A local model works the same way, e.g. `vllm serve Qwen/Qwen3-VL-8B-Instruct --port 9000` and
`VLM_URL=http://127.0.0.1:9000`.

Every request sends `chat_template_kwargs: {"enable_thinking": false}` to turn off thinking mode on
models that have one. vLLM and SGLang accept this field; hosted APIs that reject unknown parameters
return HTTP 400, and the gateway then falls back to the original instruction.

To check the configuration after starting the gateway:

```bash
curl -s -X POST http://127.0.0.1:8000/api/enhance -H 'Content-Type: application/json' \
  -d '{"task_type": "t2i", "instruction": "a cat on a table"}'
```

`"enhanced": true` means the VLM rewrote the instruction. HTTP 503 means `VLM_URL` is not set in the
gateway's environment. `"enhanced": false` means the VLM call failed; the gateway log has the error
(`VLM call failed after n attempts: ...`).

What gets rewritten:

| Task | Rewrite |
|---|---|
| `t2i` | short prompt → detailed English prompt |
| `x2i` | edit request → short English imperative instruction |
| `scene_gen` | free-form description → the 4-line `Workspace/Objects/Lighting/Background` format (already structured English input is kept) |
| `scene_edit` | edit request → up to 4 sentences in the training forms (replace, transfer, lighting, add, remove, move), checked locally and retried once |

The rewrite is decoupled from generation:
- **Rewrite only:** `POST /api/enhance` with `{task_type, instruction, images}` returns
  `processed_instruction` (plus `edits` for `scene_edit`) without generating. In the UI this is the
  **Rewrite only** button: the result replaces the instruction text so you can edit it, and automatic
  rewriting is switched off for the next generation.
- **Generate without rewriting:** send `enhance_prompt: false` to `/api/generate` (the UI switch
  under the instruction).
- **Rewrite and generate in one call:** the default `enhance_prompt: true`.

Without `VLM_URL`, or when the endpoint fails, `/api/generate` uses instructions as given. The response of `/api/generate` reports what was sent in `prompt_info`
(`input_instruction`, `processed_instruction`, `enhanced`) and the time split in
`timings` (`prompt_sec`, `generate_sec`).

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/generate` | run one request and wait for the result |
| `POST /api/jobs`, `GET /api/jobs/{id}` | the same, asynchronously (the UI uses this) |
| `POST /api/enhance` | rewrite the instruction only |
| `GET /api/sampling_defaults` | default sampling parameters per task |
| `GET /api/scene_gen/robots` | robot types and their default initial poses |
| `GET /api/records`, `GET /api/records/{id}` | stored requests and results |
| `GET /health` | backend readiness and the configured VLM |

`/api/generate` fields: `task_type` (`t2i`, `x2i`, `scene_gen`, `scene_edit`), `instruction`,
`images` (base64 or data URIs; `x2i` and `scene_edit`), `robot_arm_type` and `proprio`
(`scene_gen`; a default pose when `proprio` is omitted), `aspect_ratio` and `image_area` (`t2i`),
`enhance_prompt`, and `sampling` (`guidance_scale`, `max_tokens`, `seed`, `text_*`, `visual_*`).

## Other settings

`RECORDS_DIR` stores requests and results (`off` disables it). Image URLs in requests are rejected
unless `ALLOW_IMAGE_URLS=1`. `U1_BACKEND_TIMEOUT` (seconds, default 1800) and
`U1_BACKEND_MAX_ATTEMPTS` (default 2; a request is resent when the model returns the wrong number of
images) control backend calls. `MAX_INPUT_IMAGES`, `MAX_IMAGE_BYTES` and `MAX_IMAGE_PIXELS` limit inputs.
