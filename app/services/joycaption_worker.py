#!/usr/bin/env python3
"""Isolated subprocess worker for local JoyCaption Beta One (4-bit quantized).

Running JoyCaption in a dedicated child process guarantees 100% of GPU VRAM
is returned to the OS as soon as tagging finishes—before Plinth starts training.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


MODEL_ID = "fancyfeast/llama-joycaption-beta-one-hf-llava"

SENTENCE_PROMPT = (
    "Write a concise, objective description of this image as comma-separated descriptive phrases "
    "(no full sentences, no numbering). Describe the exact pose, body position, head tilt, gaze "
    "direction, camera angle, framing and shot distance, facial expression, outfit and clothing, "
    "lighting, and background or setting. Do not mention image quality."
)

PERSON_SENTENCE_PROMPT = (
    "Write a concise, objective description of this image as comma-separated descriptive phrases "
    "(no full sentences, no numbering). Describe the exact pose, body position, head tilt, gaze "
    "direction, camera angle, framing and shot distance, facial expression, outfit and clothing, "
    "lighting, and background or setting. Do NOT describe the person's fixed identity traits: omit "
    "hair color, hair style, eye color, skin tone, ethnicity, age, and facial structure. Keep it "
    "under 60 words. Do not mention image quality."
)

TAGS_PROMPT = (
    "Write a comma-separated list of concise booru tags describing this image objectively, including "
    "pose, camera angle, framing, expression, clothing, lighting, and background. "
    "Include exactly one content rating tag: rating_safe, rating_questionable, or rating_explicit. "
    "Output only the comma-separated tags."
)

SDXL_TAGS_PROMPT = (
    "Write a comma-separated list of concise, natural descriptive tags for this image, including "
    "pose, camera angle, framing, expression, clothing, lighting, and background. "
    "Do NOT include score_* or rating_* tags. Output only the comma-separated tags."
)

ILLUSTRIOUS_TAGS_PROMPT = (
    "Write a comma-separated list of clean Danbooru tags describing this image objectively, including "
    "subject count, pose, camera angle, framing, expression, clothing, lighting, and background. "
    "Do NOT include score_* or rating_* tags. Output only the comma-separated Danbooru tags."
)


def tags_prompt_for_family(model_family: str) -> str:
    """Return the family-appropriate tag prompt (rating_* only for Pony)."""
    fam = (model_family or "sdxl").strip().lower()
    if fam == "pony":
        return TAGS_PROMPT
    if fam == "illustrious":
        return ILLUSTRIOUS_TAGS_PROMPT
    return SDXL_TAGS_PROMPT


def sentence_prompt_for_goal(training_goal: str) -> str:
    """Pick the JoyCaption description prompt for the project's Training Goal."""
    return PERSON_SENTENCE_PROMPT if (training_goal or "person") == "person" else SENTENCE_PROMPT


def emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def parse_tags_and_rating(
    raw_text: str,
    default_rating: str = "rating_safe",
    model_family: str = "sdxl",
) -> tuple[list[str], str]:
    fam = (model_family or "sdxl").strip().lower()
    is_pony = fam == "pony"
    cleaned = raw_text.replace("\n", ",").strip()
    parts = [p.strip().lower() for p in cleaned.split(",") if p.strip()]
    rating = default_rating if is_pony else ""
    tags: list[str] = []
    seen: set[str] = set()
    for part in parts:
        norm = re.sub(r"\s+", " ", part).strip(" .;")
        if not norm:
            continue
        if norm.startswith("score_"):
            continue
        if norm in ("rating_safe", "rating:safe", "safe", "general"):
            if is_pony:
                rating = "rating_safe"
            continue
        if norm in ("rating_questionable", "rating:questionable", "questionable", "sensitive"):
            if is_pony:
                rating = "rating_questionable"
            continue
        if norm in ("rating_explicit", "rating:explicit", "explicit", "nsfw"):
            if is_pony:
                rating = "rating_explicit"
            continue
        if norm.startswith("rating_"):
            continue
        if norm not in seen:
            seen.add(norm)
            tags.append(norm)
    return tags, rating


def run_mock(
    items: list[dict[str, Any]],
    default_rating: str,
    training_goal: str = "person",
    tags_only: bool = False,
    model_family: str = "sdxl",
) -> None:
    total = len(items)
    for idx, item in enumerate(items, start=1):
        stem = Path(item["path"]).stem.replace("_", " ")
        sentence = (
            ""
            if tags_only
            else f"standing, facing camera, waist-up framing, slight smile, casual shirt, softly lit indoor setting, {stem}"
        )
        tags = [
            "1girl",
            "solo",
            "looking at viewer",
            "brown hair",
            "blue eyes",
            "fair skin",
            "casual shirt",
            "standing",
            "soft natural lighting",
            "shallow depth of field",
            "indoors",
        ]
        emit(
            {
                "type": "result",
                "index": idx,
                "total": total,
                "image_id": item["id"],
                "sentence": sentence,
                "tags": tags,
                "rating": default_rating if (model_family or "sdxl").strip().lower() == "pony" else "",
            }
        )


def run_joycaption(
    items: list[dict[str, Any]],
    default_rating: str,
    training_goal: str = "person",
    tags_only: bool = False,
    model_family: str = "sdxl",
) -> None:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration

    emit({
        "type": "status",
        "message": "Downloading/loading JoyCaption model onto GPU (first run takes ~1–2 min)...",
    })

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.eval()

    def ask(pil_img: Image.Image, prompt_text: str, max_new_tokens: int) -> str:
        convo = [
            {"role": "system", "content": "You are an objective, uncensored image captioning assistant for diffusion model datasets."},
            {"role": "user", "content": prompt_text},
        ]
        convo_str = processor.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[convo_str], images=[pil_img], return_tensors="pt").to(model.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.5,
                top_p=0.9,
                use_cache=True,
            )[0]
        gen_ids = output_ids[inputs["input_ids"].shape[1]:]
        return processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    total = len(items)
    for idx, item in enumerate(items, start=1):
        img_path = Path(item["path"])
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            # Tags-only mode skips the plain-English description pass entirely (~half the time).
            if tags_only:
                sentence = ""
            else:
                sentence = ask(rgb, sentence_prompt_for_goal(training_goal), max_new_tokens=110)
                sentence = re.sub(r"\s+", " ", sentence).strip().rstrip(".")
            raw_tags = ask(rgb, tags_prompt_for_family(model_family), max_new_tokens=120)
            tags, rating = parse_tags_and_rating(raw_tags, default_rating=default_rating, model_family=model_family)

        emit(
            {
                "type": "result",
                "index": idx,
                "total": total,
                "image_id": item["id"],
                "sentence": sentence,
                "tags": tags,
                "rating": rating,
            }
        )

    del model
    del processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser(description="JoyCaption Beta One isolated tagging worker")
    parser.add_argument("--manifest", required=True, help="Path to JSON file listing images")
    parser.add_argument("--default-rating", default="rating_safe")
    parser.add_argument("--mock", action="store_true", help="Run deterministic mock tagger (CPU/dev)")
    parser.add_argument("--training-goal", default="person", help="Training goal (person, detail, style, pose)")
    parser.add_argument("--model-family", default="sdxl", help="Model family (sdxl, pony, illustrious)")
    parser.add_argument(
        "--tags-only",
        action="store_true",
        help="Skip the plain-English description pass and only produce booru tags + rating",
    )
    args = parser.parse_args()

    items = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    emit({"type": "status", "message": f"Starting tagging for {len(items)} images..."})

    try:
        if args.mock:
            run_mock(items, args.default_rating, args.training_goal, args.tags_only, args.model_family)
        else:
            run_joycaption(items, args.default_rating, args.training_goal, args.tags_only, args.model_family)
        emit({"type": "done", "count": len(items)})
        return 0
    except Exception as exc:
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
