"""Regression tests for the training-worker ``compute_latent_cache_key`` NameError.

Commit 68ba999 added manifest-keyed ``latents_v3`` caching and hybrid preference
training to ``native_train_worker.py`` but never imported the new helpers from
``train_helpers``. Training died immediately in Live Progress with
``ERROR: name 'compute_latent_cache_key' is not defined``. The same commit also
left ``load_kohya_lora_safetensors``, ``infer_lora_dim_alpha_from_state``,
``load_starting_lora_into_modules``, ``mix_replay_schedule``,
``ZeroVramDpoReference`` and ``compute_diffusion_dpo_loss`` unimported, and the
LoRA metadata referenced a nonexistent ``opt_name`` (from 499022a).
"""

from __future__ import annotations

import ast
import builtins
import symtable
from pathlib import Path

import pytest

from app.services import native_train_worker as ntw
from app.services import train_helpers as th

REPO_ROOT = Path(__file__).resolve().parents[1]

AUDITED_FILES = [
    "app/config.py",
    "app/main.py",
    "app/routes_preferences.py",
    "app/services/native_engine.py",
    "app/services/native_prompt.py",
    "app/services/native_train_worker.py",
    "app/services/native_trainer.py",
    "app/services/native_worker.py",
    "app/services/png_info.py",
    "app/services/preference_steering.py",
    "app/services/preferences.py",
    "app/services/train_helpers.py",
]

_BUILTINS = set(dir(builtins)) | {
    "__file__", "__name__", "__doc__", "__package__", "__spec__", "__loader__",
    "__builtins__", "__debug__", "__path__",
}


def find_undefined_names(source: str, filename: str = "<src>") -> list[tuple[int, str]]:
    """Return sorted (lineno, name) for loaded names that no scope binds.

    Uses CPython's own ``symtable`` scope analysis: a name that is referenced but
    resolved as a global must be bound at module level (or be a builtin),
    otherwise it is a NameError waiting to happen.
    """
    tree = ast.parse(source, filename)
    top = symtable.symtable(source, filename, "exec")
    module_names = {
        s.get_name()
        for s in top.get_symbols()
        if s.is_assigned() or s.is_imported() or s.is_namespace()
    }
    undefined: set[str] = set()

    def walk(tbl: symtable.SymbolTable) -> None:
        for sym in tbl.get_symbols():
            name = sym.get_name()
            if sym.is_referenced() and sym.is_global() and name not in module_names and name not in _BUILTINS:
                undefined.add(name)
        for child in tbl.get_children():
            walk(child)

    walk(top)
    hits = [
        (node.lineno, node.id)
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in undefined
    ]
    return sorted(set(hits))


def test_checker_flags_missing_import_and_accepts_valid_scopes():
    bad = (
        "import os\n"
        "def f(a):\n"
        "    vals = [compute_latent_cache_key(x) for x in a]\n"
        "    return os.sep.join(vals)\n"
    )
    assert [n for _, n in find_undefined_names(bad)] == ["compute_latent_cache_key"]

    good = (
        "from math import sqrt\n"
        "CONST = 2\n"
        "class C:\n"
        "    def m(self, xs):\n"
        "        try:\n"
        "            return [sqrt(x) + CONST for x in xs if x]\n"
        "        except ValueError as exc:\n"
        "            return str(exc)\n"
        "    def n(self):\n"
        "        return lambda y: y * CONST\n"
        "g = {k: k for k in range(3)}\n"
    )
    assert find_undefined_names(good) == []


def test_worker_imports_latent_cache_key_and_preference_helpers():
    for name in (
        "compute_latent_cache_key",
        "compute_diffusion_dpo_loss",
        "ZeroVramDpoReference",
        "load_kohya_lora_safetensors",
        "infer_lora_dim_alpha_from_state",
        "load_starting_lora_into_modules",
        "mix_replay_schedule",
    ):
        assert getattr(ntw, name, None) is getattr(th, name), f"native_train_worker does not import {name}"


def test_worker_latent_cache_key_matches_helper_and_startup_path():
    kwargs = dict(
        dataset_sha="ds123",
        vae_fp="vae456",
        target_w=832,
        target_h=1152,
        enable_bucket=True,
        bucket_no_upscale=False,
        max_bucket_area=0,
        enable_face_loss_mask=True,
        face_loss_weight=2.0,
    )
    plain = ntw.compute_latent_cache_key(**kwargs)
    with_manifest = ntw.compute_latent_cache_key(**kwargs, pref_manifest_hash="mh")
    assert plain == th.compute_latent_cache_key(**kwargs)
    assert with_manifest == th.compute_latent_cache_key(**kwargs, pref_manifest_hash="mh")
    assert plain != with_manifest
    assert len(plain) == 20 and all(c in "0123456789abcdef" for c in plain)

    src = Path(ntw.__file__).read_text(encoding="utf-8")
    # Startup path in run_training: key builder -> latents_<key>.pt cache file.
    assert "latent_key = compute_latent_cache_key(" in src
    assert 'latent_cache_path = cache_root / f"latents_{latent_key}.pt"' in src
    # LoRA metadata records the optimizer that was actually built.
    assert "optimizer_name=opt_name" not in src
    assert "optimizer_name=opt_choice," in src


@pytest.mark.parametrize("rel", AUDITED_FILES)
def test_no_undefined_names(rel: str):
    path = REPO_ROOT / rel
    found = find_undefined_names(path.read_text(encoding="utf-8"), rel)
    assert not found, f"{rel} references undefined names: " + ", ".join(
        f"{n} (line {ln})" for ln, n in found
    )

