"""Goal-aware caption assembly, tag stripping, bulk edits, and JoyCaption subprocess runner."""

from __future__ import annotations

import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

from app.state import project_store


_PERSON_NOUNS = (
    r"(?:wom[ae]n|m[ae]n|person|people|girls?|boys?|lady|ladies|gentlem[ae]n|guy|guys|"
    r"males?|females?|child|children|kids?|teens?|teenagers?|adults?|models?|figures?|individuals?|"
    r"elderly|seniors?)"
)


# Tag stripping vocabularies tailored to each Training Goal
PERSON_IDENTITY_PATTERNS = [
    # Hair color, length, texture, and hairstyle (both booru tags and JoyCaption phrases)
    r"\b(?:(?:very|slightly|softly|neatly|loosely)\s+)?(?:(?:long|short|medium|medium-length|shoulder-length|waist-length|chin-length|collarbone-length|cropped|flowing|voluminous|thick|thin|fine|sleek|tousled|layered|curly|wavy|straight|messy|braided|slicked-back|frizz(?:y)?|blonde|blond|brown|brunette|black|red|auburn|ginger|grey|gray|white|silver|chestnut|platinum|golden|copper|sandy|jet|dirty|honey|strawberry|dark|light)(?:\s+(?:and\s+)?|-)?){1,4}\s*hair\b",
    r"\b(?:hair\s+(?:is|falls|cascades|styled|pulled|tied|parted|swept|tucked|framing|in\s+a\s+\w+)(?:[^,;]*)?)",
    r"\b(?:ponytail|pigtails|twintails|hair\s+bun|messy\s+bun|top\s+knot|french\s+braid|braids|cornrows|dreadlocks|afro|pixie\s+cut|bob\s+cut|bob\s+haircut|bangs|fringe|side\s+part|middle\s+part|center\s+part|hairline|receding\s+hairline|balding|shaved\s+head|buzz\s+cut)\b",
    r"\b(?:brunette|redhead|(?:blonde|blond|ginger)\s+(?:locks|strands|waves|curls|bangs))\b",
    # Eyes, eyebrows, and eyelashes
    r"\b(?:(?:bright|piercing|deep|pale|warm|dark|light|large|small|wide|narrow|almond-shaped|round|hooded|deep-set|expressive|striking)\s+){0,2}(?:blue|green|brown|hazel|grey|gray|amber|dark|light|almond-shaped)\s+eyes?\b",
    r"\beyes?\s+(?:are|is)\s+(?:blue|green|brown|hazel|grey|gray|amber|dark|light|bright|piercing|almond-shaped|round|wide)\b",
    r"\b(?:thick|thin|bushy|arched|dark|light|blonde|brown|well-defined|groomed|full|sparse|heavy|long|curled)\s+(?:[\w-]+\s+)?(?:eyebrows?|brows?|eyelashes?|lashes?)\b",
    # Skin tone, complexion, and facial marks
    r"\b(?:fair|pale|tan|tanned|sun-kissed|olive|dark|brown|ebony|light|porcelain|ivory|bronze|golden|warm|cool|rosy|flushed|freckled|clear|smooth|blemished|weathered)\s+(?:skin|complexion|skin\s+tone)\b",
    r"\b(?:skin\s+tone|complexion)\b",
    r"\b(?:freckles?|freckled(?:\s+(?:nose|cheeks|face|skin))?|mole|beauty\s+mark|dimples?|birthmark|facial\s+scar)\b",
    # Facial structure, nose, lips, cheeks, jaw, chin, and facial hair
    r"\b(?:high\s+cheekbones|prominent\s+cheekbones|defined\s+cheekbones|rosy\s+cheeks|chubby\s+cheeks|oval\s+face|round\s+face|heart-shaped\s+face|square\s+face|angular\s+face|long\s+face|narrow\s+face|square\s+jaw|sharp\s+jawline|defined\s+jawline|soft\s+jawline|strong\s+jaw|pointed\s+chin|cleft\s+chin|double\s+chin)\b",
    r"\b(?:full\s+lips|thin\s+lips|plump\s+lips|pouty\s+lips|pink\s+lips|natural\s+lips|button\s+nose|aquiline\s+nose|straight\s+nose|small\s+nose|narrow\s+nose|wide\s+nose|upturned\s+nose|prominent\s+nose)\b",
    r"\b(?:beard|mustache|moustache|goatee|stubble|facial\s+hair|sideburns|clean-shaven)\b",
    # Ethnicity / identity. Bare color-like or ambiguous words ("black", "white", "asian", "indian")
    # are ONLY identity when they directly describe a person ("black woman", "asian man");
    # otherwise they are clothing / scene / food descriptors ("black dress", "asian architecture")
    # and must be preserved. The person noun itself is kept via lookahead.
    r"\b(?:caucasian|latina|latino|hispanic|african[\s-]+american|middle[\s-]+eastern|mixed[\s-]+race)"
    r"(?=\s+(?:[\w-]+\s+){0,2}?" + _PERSON_NOUNS + r"\b|\s*$)"
    r"|\b(?:black|white|asian|east\s+asian|south\s+asian|southeast\s+asian|indian|native\s+american)"
    r"(?=\s+(?:[\w-]+\s+){0,1}?" + _PERSON_NOUNS + r"\b)",
    # Standalone booru-style identity tags (whole tag only, never inside a phrase).
    r"^(?:black|white|asian|indian|caucasian|latina|latino|hispanic|african[\s-]+american|"
    r"middle[\s-]+eastern|mixed[\s-]+race|dark[\s-]+skinned(?:\s+(?:female|male))?|"
    r"(?:dark|light|pale)\s+skin\s+(?:female|male))$",
]

DETAIL_FEATURE_PATTERNS = [
    r"\b(skin texture|skin pores|visible pores|detailed skin|realistic skin|fine skin|smooth skin|blemishes|goosebumps)\b",
    r"\b(detailed eyes|iris texture|catching light|eyelashes|pupil|detailed iris)\b",
    r"\b(detailed anatomy|anatomical detail|muscle definition|veins|collarbone|detailed hands|detailed fingers)\b",
]

STYLE_LIGHTING_PATTERNS = [
    r"\b(cinematic|film grain|35mm|analog|bokeh|shallow depth of field|depth of field|vignette|lens flare)\b",
    r"\b(soft lighting|natural lighting|soft natural lighting|golden hour|dramatic lighting|rim lighting|studio lighting|chiaroscuro|backlit|backlight|warm tones|cool tones|color grading|high contrast|muted colors)\b",
    r"\b(photorealistic|hyperrealistic|realistic|photo|photograph|raw photo|candid photo|editorial|vintage|retro|noir|moody|ethereal|aesthetic)\b",
]

POSE_CONCEPT_PATTERNS = [
    r"\b(standing|sitting|seated|kneeling|lying|lying down|leaning|crouching|squatting|bending over|arching back|crossed legs|arms crossed|hands on hips|hand on hip|reaching|stretching)\b",
    r"\b(from behind|from side|profile view|three-quarter view|looking back|looking over shoulder|from above|from below|low angle|high angle|dutch angle|contrapposto)\b",
]


def _matches_any(tag: str, patterns: list[str]) -> bool:
    low = tag.lower().strip()
    return any(re.search(pat, low) for pat in patterns)


def strip_tags_for_goal(
    tags: list[str],
    training_goal: str,
    focus_note: str = "",
) -> tuple[list[str], list[str]]:
    """Filter booru tags according to the selected Training Goal.

    Returns (kept_tags, stripped_tags).
    """
    patterns_by_goal = {
        "person": PERSON_IDENTITY_PATTERNS,
        "detail": DETAIL_FEATURE_PATTERNS,
        "style": STYLE_LIGHTING_PATTERNS,
        "pose": POSE_CONCEPT_PATTERNS,
    }
    patterns = list(patterns_by_goal.get(training_goal, []))

    # For detail/feature mode, also normalize words explicitly named in the user's focus note
    if training_goal == "detail" and focus_note.strip():
        focus_words = [
            w.lower()
            for w in re.findall(r"[a-zA-Z]{3,}", focus_note)
            if w.lower() not in {"and", "the", "with", "for", "very", "more", "natural", "realistic", "detailed"}
        ]
        for word in focus_words:
            patterns.append(rf"\b{re.escape(word)}\b")

    kept: list[str] = []
    stripped: list[str] = []
    seen: set[str] = set()
    for raw_tag in tags:
        tag = re.sub(r"\s+", " ", raw_tag.strip())
        if not tag:
            continue
        low = tag.lower()
        if low in seen:
            continue
        seen.add(low)
        if patterns and _matches_any(low, patterns):
            stripped.append(tag)
        else:
            kept.append(tag)
    return kept, stripped


def split_caption_clauses(text: str) -> list[str]:
    """Split a JoyCaption description into clean comma-separated clauses."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    clauses: list[str] = []
    for raw in re.split(r"[,;\n]", cleaned):
        clause = raw.strip().strip(".").strip()
        clause = re.sub(r"^(and|with)\s+", "", clause, flags=re.IGNORECASE).strip()
        if clause:
            clauses.append(clause)
    return clauses


_CLAUSE_GLUE_WORDS = {
    "a", "an", "the", "and", "or", "with", "of", "in", "on", "to", "for",
    "has", "have", "having", "her", "his", "their", "its", "very", "slightly",
    "distinctive", "noticeable", "natural", "soft", "subtle", "light",
}


_HAIR_MODIFIER = (
    r"(?:very|slightly|softly|neatly|loosely|long|short|medium|medium-length|shoulder-length|waist-length|"
    r"chin-length|collarbone-length|cropped|flowing|voluminous|thick|thin|fine|sleek|tousled|layered|curly|"
    r"wavy|straight|messy|braided|slicked-back|slicked|frizzy|frizz|blonde|blond|brown|brunette|black|red|"
    r"auburn|ginger|grey|gray|white|silver|chestnut|platinum|golden|copper|sandy|jet|dirty|honey|strawberry|"
    r"dark|light)"
)
_HAIR_COMMA_RE = re.compile(
    r"\b" + _HAIR_MODIFIER + r"(?:\s*,\s*(?:and\s+)?" + _HAIR_MODIFIER + r")+(?=\s+hair\b)",
    re.IGNORECASE,
)


def join_hair_modifier_commas(text: str) -> str:
    """Re-join comma-separated hair modifiers so "long, wavy, black hair" stays one identity phrase.

    Without this, clause splitting on commas leaves dangling fragments such as
    "A woman with long, is wearing a dress" after "black hair" is stripped.
    """
    return _HAIR_COMMA_RE.sub(lambda m: re.sub(r"\s*,\s*", " ", m.group(0)), text or "")


def _fix_indefinite_articles(text: str) -> str:
    """Fix "an"/"a" agreement after an identity word was removed ("an African American man" -> "a man")."""
    def repl(m: re.Match) -> str:
        art, word = m.group(1), m.group(2)
        vowel_sound = word[0].lower() in "aeiou" and not re.match(r"^(?:uni|use|usu|eu|one)", word, re.IGNORECASE)
        if art.lower() == "an" and not vowel_sound:
            fixed = "a"
        elif art.lower() == "a" and vowel_sound:
            fixed = "an"
        else:
            return m.group(0)
        if art[0].isupper():
            fixed = fixed.capitalize()
        return f"{fixed} {word}"

    return re.sub(r"\b([Aa]n?)\s+([A-Za-z]+)", repl, text)


def strip_sentence_for_goal(
    sentence: str,
    training_goal: str,
    focus_note: str = "",
) -> tuple[str, list[str]]:
    """Strip leaked goal-conflicting clauses from a JoyCaption description string.

    For Person runs, strips both standalone identity clauses (e.g. "shoulder-length wavy
    auburn hair", "bright green eyes") and embedded identity phrases (e.g. "woman with
    long brown hair wearing a red jacket" -> "woman wearing a red jacket") without
    mangling non-identity pose, clothing, lighting, or setting descriptions.
    """
    if training_goal == "person":
        sentence = join_hair_modifier_commas(sentence)
    clauses = split_caption_clauses(sentence)
    if not clauses:
        return "", []

    if training_goal != "person":
        kept_clauses, stripped = strip_tags_for_goal(clauses, training_goal, focus_note)
        return ", ".join(kept_clauses), stripped

    kept_clauses: list[str] = []
    stripped: list[str] = []

    for clause in clauses:
        if not _matches_any(clause, PERSON_IDENTITY_PATTERNS):
            kept_clauses.append(clause)
            continue

        # Remove matched identity spans from the clause to see if non-identity info remains
        remainder = clause
        matched_spans: list[str] = []
        for pat in PERSON_IDENTITY_PATTERNS:
            for m in re.finditer(pat, remainder, flags=re.IGNORECASE):
                frag = m.group(0).strip()
                if frag and frag.lower() not in {s.lower() for s in matched_spans}:
                    matched_spans.append(frag)
            remainder = re.sub(pat, " ", remainder, flags=re.IGNORECASE)

        # Clean dangling connectors left behind by removed identity spans
        remainder = re.sub(r"\b(?:with|and|or|has|having)\s+(?=(?:with|and|or|wearing|standing|sitting|looking|smiling|in|on|at|by)\b|$)", " ", remainder, flags=re.IGNORECASE)
        remainder = re.sub(r"^(?:with|and|or|has|having)\s+", "", remainder.strip(), flags=re.IGNORECASE)
        remainder = re.sub(r"\s+(?:with|and|or|has|having|her|his|their|a|an|the)$", "", remainder.strip(), flags=re.IGNORECASE)
        remainder = re.sub(r"\s+", " ", remainder).strip(" ,;.-")
        if matched_spans:
            remainder = _fix_indefinite_articles(remainder)

        meaningful_words = [
            w for w in re.findall(r"[a-zA-Z0-9]+", remainder.lower())
            if w not in _CLAUSE_GLUE_WORDS
        ]
        if not meaningful_words:
            stripped.append(clause)
        else:
            kept_clauses.append(remainder)
            stripped.extend(matched_spans or [clause])

    return ", ".join(kept_clauses), stripped


def ensure_trigger_prefix(caption: str, trigger_word: str) -> str:
    """Normalize a caption so it starts with exactly one "<trigger>, " prefix."""
    trigger = (trigger_word or "").strip().strip(",").strip()
    tokens = [t.strip() for t in (caption or "").split(",") if t.strip()]
    if not trigger:
        return ", ".join(tokens)
    tokens = [t for t in tokens if t.lower() != trigger.lower()]
    return ", ".join([trigger] + tokens)


def limit_caption_segments(caption: str, max_segments: int = 40) -> str:
    """Keep captions comfortably inside max_token_length = 225 by capping segment count."""
    tokens = [t.strip() for t in (caption or "").split(",") if t.strip()]
    return ", ".join(tokens[:max_segments])


def assemble_caption(
    trigger_word: str,
    model_family: str,
    sentence: str,
    tags: list[str],
    rating: str = "rating_safe",
    use_pony_score_tags: bool = False,
    tags_only: bool = False,
) -> str:
    """Assemble the final Kohya .txt caption string for Pony, Standard SDXL, or Illustrious.

    tags_only=True skips the plain-English JoyCaption description clauses entirely:
    "<trigger>, [score tags], [photo, realistic, rating if pony], <kept booru tags>".
    """
    parts: list[str] = []
    # Always lead with the trigger as its own comma-separated segment ("<trigger>, ...") so
    # Kohya shuffle_caption + keep_tokens = 1 protects ONLY the trigger.
    trigger = trigger_word.strip().strip(",").strip()
    if trigger:
        parts.append(trigger)

    if model_family == "pony":
        if use_pony_score_tags:
            parts.extend(["score_9", "score_8_up", "score_7_up"])
        parts.extend(["photo", "realistic"])
        if rating:
            parts.append(rating.strip())

    # JoyCaption output is split into comma-separated clauses so caption shuffling works and a
    # whole sentence never becomes one giant unshuffleable segment.
    if not tags_only:
        for clause in split_caption_clauses(sentence):
            parts.append(clause)

    existing_lower = {p.lower() for p in parts}
    for tag in tags:
        t = re.sub(r"\s+", " ", tag.strip())
        if not t:
            continue
        if model_family != "pony" and (t.lower().startswith("rating_") or t.lower().startswith("score_")):
            continue
        if t.lower() not in existing_lower:
            existing_lower.add(t.lower())
            parts.append(t)

    return limit_caption_segments(ensure_trigger_prefix(", ".join(parts), trigger))


def write_caption_file(subset_dir: Path, image_filename: str, caption_text: str) -> Path:
    """Write the .txt caption file next to a cropped training image."""
    txt_path = subset_dir / f"{Path(image_filename).stem}.txt"
    txt_path.write_text(caption_text.strip(), encoding="utf-8")
    return txt_path


def apply_bulk_caption_edit(
    captions: list[str],
    action: str,
    value: str,
    replace_with: str = "",
) -> list[str]:
    """Apply a bulk tag/text edit across a list of caption strings."""
    val = value.strip()
    updated: list[str] = []

    for cap in captions:
        if action == "find_replace":
            updated.append(cap.replace(val, replace_with))
            continue

        tokens = [t.strip() for t in cap.split(",") if t.strip()]
        if action == "remove_tag":
            target_low = val.lower()
            tokens = [t for t in tokens if t.lower() != target_low]
        elif action == "prepend_tag":
            if not any(t.lower() == val.lower() for t in tokens):
                # Keep the leading trigger-word segment first so keep_tokens = 1 still protects it.
                tokens.insert(1 if len(tokens) > 1 else 0, val)
        elif action == "append_tag":
            if not any(t.lower() == val.lower() for t in tokens):
                tokens.append(val)
        updated.append(", ".join(tokens))

    return updated


def _pick_joycaption_python() -> str:
    """Pick the container's GPU PyTorch Python for the JoyCaption worker.

    Order: JOYCAPTION_PYTHON env -> PLINTH_NATIVE_PYTHON env -> find_native_python()
    (which probes for an interpreter with torch) -> common system Pythons -> sys.executable.
    """
    for key in ("JOYCAPTION_PYTHON", "PLINTH_NATIVE_PYTHON"):
        cand = (os.environ.get(key) or "").strip()
        if cand and Path(cand).is_file():
            return cand
    try:
        from app.services.native_engine import find_native_python

        found = find_native_python()
        if found and Path(found).is_file():
            return found
    except Exception:
        pass
    for cand in ("/opt/conda/bin/python", "/usr/local/bin/python3", "/usr/bin/python3", sys.executable):
        if cand and Path(cand).is_file():
            return cand
    return sys.executable


class CaptionJobManager:
    """Runs JoyCaption Beta One in an isolated subprocess per project."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def get_status(self, slug: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(slug)
            return dict(job) if job else {"status": "idle", "processed": 0, "total": 0, "message": ""}

    def _update(self, slug: str, **kwargs: Any) -> None:
        with self._lock:
            if slug in self._jobs:
                self._jobs[slug].update(kwargs)

    def start_tagging(
        self,
        slug: str,
        use_pony_score_tags: bool = False,
        strip_goal_tags: bool = True,
        rating_default: str = "rating_safe",
        overwrite_existing: bool = True,
        mock_mode: bool = False,
        tags_only: Optional[bool] = None,
    ) -> dict[str, Any]:
        project = project_store.load_project(slug)
        if not project:
            raise ValueError(f"Project '{slug}' not found.")

        subset_dir_str = project.get("cropped_dir")
        if not subset_dir_str or not Path(subset_dir_str).exists():
            raise ValueError("Please apply crops in Step 2 before generating captions.")

        if tags_only is None:
            tags_only = bool(project.get("tags_only_captions", False))

        subset_dir = Path(subset_dir_str)
        targets = []
        for img in project.get("images", []):
            if not img.get("cropped") or not img.get("cropped_filename"):
                continue
            if not overwrite_existing and img.get("caption_raw"):
                continue
            img_path = subset_dir / img["cropped_filename"]
            if img_path.exists():
                targets.append({"id": img["id"], "path": str(img_path), "filename": img["cropped_filename"]})

        if not targets:
            raise ValueError("No cropped images available to tag.")

        job = {
            "status": "running",
            "processed": 0,
            "total": len(targets),
            "message": "Launching isolated JoyCaption Beta One worker...",
            "error": None,
        }
        with self._lock:
            self._jobs[slug] = job

        thread = threading.Thread(
            target=self._run_worker,
            args=(
                slug,
                targets,
                subset_dir,
                use_pony_score_tags,
                strip_goal_tags,
                rating_default,
                mock_mode,
                project.get("training_goal", "person"),
                bool(tags_only),
            ),
            daemon=True,
        )
        thread.start()
        return dict(job)

    def _run_worker(
        self,
        slug: str,
        targets: list[dict[str, Any]],
        subset_dir: Path,
        use_pony_score_tags: bool,
        strip_goal_tags: bool,
        rating_default: str,
        mock_mode: bool,
        training_goal: str = "person",
        tags_only: bool = False,
    ) -> None:
        worker_script = Path(__file__).resolve().parent / "joycaption_worker.py"
        python_exe = sys.executable if mock_mode else _pick_joycaption_python()

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump(targets, tmp)
            manifest_path = Path(tmp.name)

        cmd = [
            python_exe,
            str(worker_script),
            "--manifest",
            str(manifest_path),
            "--default-rating",
            rating_default,
        ]
        cmd.extend(["--training-goal", training_goal or "person"])
        _proj = project_store.load_project(slug) or {}
        cmd.extend(["--model-family", str(_proj.get("model_family") or "sdxl")])
        if mock_mode:
            cmd.append("--mock")
        if tags_only:
            cmd.append("--tags-only")

        try:
            env = dict(os.environ)
            env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
            env["PYTHONUNBUFFERED"] = "1"
            self._update(slug, message="Starting JoyCaption worker...")

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env,
            )
            # Drain stderr continuously in the background so tqdm / Hugging Face
            # progress bars can never fill the 64 KB pipe buffer and deadlock the worker.
            stderr_tail: collections.deque[str] = collections.deque(maxlen=60)

            def _drain_stderr(stream=proc.stderr) -> None:
                if stream is None:
                    return
                try:
                    for err_line in stream:
                        stderr_tail.append(err_line)
                except Exception:
                    pass

            stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
            stderr_thread.start()
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                etype = event.get("type")
                if etype == "status":
                    self._update(slug, message=event.get("message", ""))
                elif etype == "result":
                    self._apply_single_result(
                        slug=slug,
                        subset_dir=subset_dir,
                        image_id=event["image_id"],
                        sentence=event.get("sentence", ""),
                        tags=event.get("tags", []),
                        rating=event.get("rating", rating_default),
                        use_pony_score_tags=use_pony_score_tags,
                        strip_goal_tags=strip_goal_tags,
                        tags_only=tags_only,
                    )
                    self._update(
                        slug,
                        processed=int(event.get("index", 0)),
                        message=f"Tagged {event.get('index', 0)} / {len(targets)} images...",
                    )
                elif etype == "error":
                    self._update(slug, status="error", error=event.get("message", "Worker failed"))

            rc = proc.wait()
            stderr_thread.join(timeout=5)
            stderr_out = "".join(stderr_tail)
            if rc != 0:
                current = self.get_status(slug)
                if current.get("status") != "error":
                    self._update(
                        slug,
                        status="error",
                        error=(stderr_out.strip() or f"JoyCaption worker exited with code {rc}")[-400:],
                    )
            else:
                self._update(
                    slug,
                    status="completed",
                    processed=len(targets),
                    message="Captioning complete — JoyCaption subprocess exited and freed 100% of GPU VRAM.",
                )
        except Exception as exc:
            self._update(slug, status="error", error=f"{type(exc).__name__}: {exc}")
        finally:
            manifest_path.unlink(missing_ok=True)

    def _apply_single_result(
        self,
        slug: str,
        subset_dir: Path,
        image_id: str,
        sentence: str,
        tags: list[str],
        rating: str,
        use_pony_score_tags: bool,
        strip_goal_tags: bool,
        tags_only: bool = False,
    ) -> None:
        project = project_store.load_project(slug)
        if not project:
            return

        goal = project.get("training_goal", "person")
        focus_note = project.get("focus_note", "")
        model_family = project.get("model_family", "sdxl")
        trigger = project.get("trigger_word", "ohwx")

        if strip_goal_tags:
            final_tags, stripped_tags = strip_tags_for_goal(tags, goal, focus_note)
            if sentence:
                sentence, stripped_sentence = strip_sentence_for_goal(sentence, goal, focus_note)
                if stripped_sentence:
                    seen_s = {t.lower() for t in stripped_tags}
                    for s in stripped_sentence:
                        if s.lower() not in seen_s:
                            seen_s.add(s.lower())
                            stripped_tags.append(s)
        else:
            final_tags, stripped_tags = tags, []

        # Normalize captions saved by older versions (e.g. Pony score tags ahead of the trigger)
        # so keep_tokens = 1 always protects exactly the trigger segment.
        for img in project.get("images", []):
            if img.get("id") != image_id and img.get("caption_raw") and img.get("cropped_filename"):
                normalized = ensure_trigger_prefix(img["caption_raw"], trigger)
                if normalized != img["caption_raw"]:
                    img["caption_raw"] = normalized
                    write_caption_file(subset_dir, img["cropped_filename"], normalized)

        raw_caption = assemble_caption(
            trigger_word=trigger,
            model_family=model_family,
            sentence=sentence,
            tags=final_tags,
            rating=rating,
            use_pony_score_tags=use_pony_score_tags,
            tags_only=tags_only,
        )

        for img in project.get("images", []):
            if img.get("id") == image_id:
                img["caption_sentence"] = "" if tags_only else sentence
                img["caption_tags"] = final_tags
                img["caption_stripped_tags"] = stripped_tags
                img["caption_rating"] = rating
                img["caption_raw"] = raw_caption
                if img.get("cropped_filename"):
                    write_caption_file(subset_dir, img["cropped_filename"], raw_caption)
                break

        project_store.save_project(slug, project)


caption_job_manager = CaptionJobManager()
