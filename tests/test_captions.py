"""Unit tests for goal-aware tag stripping, model-family formatting, and bulk edits."""

from __future__ import annotations

from app.services.captions import (
    apply_bulk_caption_edit,
    assemble_caption,
    strip_sentence_for_goal,
    strip_tags_for_goal,
)


def test_strip_tags_person_goal():
    tags = ["1girl", "brown hair", "blue eyes", "fair skin", "red jacket", "outdoor park", "smiling"]
    kept, stripped = strip_tags_for_goal(tags, "person")
    assert "brown hair" in stripped
    assert "blue eyes" in stripped
    assert "fair skin" in stripped
    assert "red jacket" in kept
    assert "outdoor park" in kept


def test_strip_tags_detail_goal_uses_focus_note():
    tags = ["1girl", "skin pores", "detailed skin", "hazel freckles", "standing", "cafe"]
    kept, stripped = strip_tags_for_goal(tags, "detail", focus_note="realistic hazel freckles and pores")
    assert "skin pores" in stripped
    assert "detailed skin" in stripped
    assert "hazel freckles" in stripped
    assert "standing" in kept
    assert "cafe" in kept


def test_strip_tags_style_and_pose():
    style_kept, style_stripped = strip_tags_for_goal(["1girl", "film grain", "golden hour", "blue dress"], "style")
    assert "film grain" in style_stripped
    assert "golden hour" in style_stripped
    assert "blue dress" in style_kept

    pose_kept, pose_stripped = strip_tags_for_goal(["1girl", "kneeling", "looking back", "red dress"], "pose")
    assert "kneeling" in pose_stripped
    assert "looking back" in pose_stripped
    assert "red dress" in pose_kept


def test_assemble_caption_by_model_family():
    pony_default = assemble_caption(
        trigger_word="ohwx woman",
        model_family="pony",
        sentence="A woman smiling outdoors.",
        tags=["1girl", "solo", "park"],
        rating="rating_safe",
        use_pony_score_tags=False,
    )
    assert pony_default.startswith("ohwx woman, photo, realistic, rating_safe, A woman smiling outdoors")
    assert "score_9" not in pony_default

    pony_scored = assemble_caption(
        trigger_word="ohwx woman",
        model_family="pony",
        sentence="A woman smiling outdoors",
        tags=["1girl"],
        rating="rating_safe",
        use_pony_score_tags=True,
    )
    assert pony_scored.startswith("ohwx woman, score_9, score_8_up, score_7_up, photo, realistic, rating_safe")

    sdxl = assemble_caption(
        trigger_word="ohwx woman",
        model_family="sdxl",
        sentence="A woman smiling outdoors",
        tags=["1girl", "rating_safe", "score_9", "park"],
        rating="rating_safe",
        use_pony_score_tags=True,
    )
    assert "rating_safe" not in sdxl
    assert "score_9" not in sdxl
    assert sdxl.startswith("ohwx woman, A woman smiling outdoors")


def test_bulk_caption_edits():
    caps = ["ohwx woman, blurry, park", "ohwx woman, blurry, beach"]
    removed = apply_bulk_caption_edit(caps, "remove_tag", "blurry")
    assert removed == ["ohwx woman, park", "ohwx woman, beach"]

    prepended = apply_bulk_caption_edit(removed, "prepend_tag", "photo")
    assert all(c.startswith("ohwx woman, photo, ") for c in prepended)

    appended = apply_bulk_caption_edit(removed, "append_tag", "candid")
    assert all(c.endswith(", candid") for c in appended)

    replaced = apply_bulk_caption_edit(removed, "find_replace", "ohwx woman", "elena woman")
    assert all(c.startswith("elena woman") for c in replaced)


def test_strip_joycaption_person_identity_clauses():
    sentence = (
        "standing in a sunlit park, shoulder-length wavy auburn hair, bright green eyes, "
        "woman with long brown hair and freckled nose wearing a red denim jacket, "
        "soft natural lighting, slight smile"
    )
    cleaned, stripped = strip_sentence_for_goal(sentence, "person")
    low = cleaned.lower()
    assert "auburn hair" not in low
    assert "green eyes" not in low
    assert "brown hair" not in low
    assert "freckled" not in low
    assert "standing in a sunlit park" in low
    assert "wearing a red denim jacket" in low
    assert "soft natural lighting" in low
    assert "slight smile" in low
    assert stripped
