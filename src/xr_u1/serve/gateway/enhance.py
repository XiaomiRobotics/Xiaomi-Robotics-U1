"""VLM prompt enhancement for t2i and x2i (rules carried over from api_server_v3.py)."""

from __future__ import annotations

from PIL import Image

from .images import vlm_image_url
from .vlm_client import VLMClient


def t2i_enhancement_prompt(user_text: str) -> str:
    return f"""You are an expert at writing detailed image generation prompts for an AI image generation model.

The user wants to generate an image with this brief description:
"{user_text}"

Your task is to expand this brief description into a rich, detailed, and visually compelling image generation prompt.

### Rules
1. The output MUST be in English. If the user input is in another language, translate and expand it into English.
2. Build around the user's core idea — do NOT change the main subject or scene they described.
3. Add reasonable visual details that enhance the image quality: colors, materials, textures, lighting, composition.
4. If the user has specified an art style (e.g., oil painting, watercolor, cartoon, cyberpunk, anime), you MUST preserve that style exactly. Do NOT change it to a different style.
5. If the user has NOT specified an art style, do NOT add any style descriptor (e.g., photorealistic, oil painting, anime). Let the content speak for itself.
6. Use concrete visual terms, avoid abstract or subjective words (e.g., beautiful, nice, amazing, elegant).
7. Keep the prompt concise but detailed — do not be overly verbose, but do not omit important visual details.
8. The total prompt length MUST be within 500 words.
9. Output ONLY the expanded prompt text, no extra text, no markdown, no quotes around the output.

### Examples
User: "a cat on a sofa"
Output: A fluffy orange tabby cat sitting comfortably on a dark blue velvet sofa, warm afternoon sunlight streaming through a nearby window casting soft shadows on the floor, living room with wooden furniture and a green plant in the background.

User: "赛博朋克城市"
Output: A sprawling cyberpunk city at night, towering skyscrapers covered in glowing neon signs and holographic advertisements, rain-slicked streets reflecting pink and blue lights, dense fog hovering between buildings, flying vehicles weaving through the skyline.

### Output
"""


def x2i_enhancement_prompt(user_text: str) -> str:
    return f"""You are an expert at refining image editing instructions for an AI image generation model.

The user wants to edit an image with this instruction:
"{user_text}"

Your task is to translate and lightly refine the user's editing instruction into clear, concise English.

### Rules
1. The output MUST be in English. If the user input is in another language, translate it to English.
2. ONLY rewrite the user's editing instruction. Do NOT describe the original scene or unchanged elements.
3. Do NOT add elements, objects, or changes that the user did NOT mention.
4. Keep the output SHORT and DIRECT. Only add minimal visual details (e.g., color, material) when the user's intent is ambiguous. Do NOT over-describe.
5. Each sentence MUST start with an imperative verb (e.g., Change, Add, Remove, Replace, Turn, Make).
6. Output ONLY the rewritten instruction, no extra text, no markdown, no quotes.

### Examples
User instruction: "change the table to marble"
Output: Change the table to a marble table.

User instruction: "把红色桌布变成蓝色"
Output: Change the red tablecloth to a blue tablecloth.

User instruction: "把桌子换成大理石，再加一个红色花瓶"
Output: Change the table to a marble table. Add a red vase.

### Output
"""


def enhance_t2i(vlm: VLMClient, text: str) -> str | None:
    result = vlm.chat([{"role": "user", "content": t2i_enhancement_prompt(text)}])
    return result.strip() if result else None


def enhance_x2i(vlm: VLMClient, text: str, images: list[Image.Image]) -> str | None:
    content = [{"type": "text", "text": x2i_enhancement_prompt(text)}]
    content += [{"type": "image_url", "image_url": {"url": vlm_image_url(img)}} for img in images]
    result = vlm.chat([{"role": "user", "content": content}])
    return result.strip() if result else None
