"""Static AST signature-binding guard for calls into Plinth modules."""

from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _collect_target_files() -> list[Path]:
    files = sorted((REPO_ROOT / "app" / "services").glob("*.py"))
    exp_routes = REPO_ROOT / "app" / "routes_experimental.py"
    if exp_routes.is_file():
        files.append(exp_routes)
    return files


def _check_call_binding(
    call: ast.Call,
    target: object,
    target_name: str,
    rel: str,
    errors: list[str],
) -> bool:
    if not callable(target):
        return False
    if any(isinstance(a, ast.Starred) for a in call.args):
        return False
    if any(kw.arg is None for kw in call.keywords):
        return False
    try:
        sig = inspect.signature(target)
    except (ValueError, TypeError):
        return False
    pos = [object() for _ in call.args]
    kw = {k.arg: object() for k in call.keywords if k.arg is not None}
    try:
        sig.bind(*pos, **kw)
    except TypeError as exc:
        errors.append(f"{rel}:{call.lineno} -> {target_name}: {exc}")
    return True


def test_all_service_calls_bind_to_real_signatures():
    """Every static call from app/services and routes_experimental into app.* must bind."""
    files = _collect_target_files()
    assert files, "No service modules found"

    errors: list[str] = []
    checked = 0

    for fpath in files:
        rel = str(fpath.relative_to(REPO_ROOT))
        mod_name = ".".join(fpath.relative_to(REPO_ROOT).with_suffix("").parts)
        src = fpath.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fpath))

        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            # GPU-only worker scripts that import torch/diffusers at module level
            # may not be importable in the lightweight web venv; still parse their imports.
            mod = None

        imported: dict[str, tuple[str, object]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("app."):
                try:
                    src_mod = importlib.import_module(node.module)
                except Exception:
                    continue
                for alias in node.names:
                    asname = alias.asname or alias.name
                    if hasattr(src_mod, alias.name):
                        imported[asname] = (f"{node.module}.{alias.name}", getattr(src_mod, alias.name))
                    else:
                        errors.append(f"{rel}:{node.lineno} -> {node.module}.{alias.name}: imported symbol does not exist")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("app."):
                        try:
                            imported[alias.asname or alias.name] = (alias.name, importlib.import_module(alias.name))
                        except Exception:
                            pass

        local_defs: dict[str, tuple[str, object]] = {}
        if mod is not None:
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if hasattr(mod, node.name):
                        local_defs[node.name] = (f"{mod_name}.{node.name}", getattr(mod, node.name))

        def _visit_calls(node: ast.AST, current_cls: type | None = None) -> None:
            nonlocal checked
            if isinstance(node, ast.ClassDef):
                cls_obj = getattr(mod, node.name, None) if mod is not None else None
                for child in node.body:
                    _visit_calls(child, cls_obj if isinstance(cls_obj, type) else None)
                return

            if isinstance(node, ast.Call):
                target = None
                target_name = ""
                if isinstance(node.func, ast.Name):
                    if node.func.id in imported:
                        target_name, target = imported[node.func.id]
                    elif node.func.id in local_defs:
                        target_name, target = local_defs[node.func.id]
                elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    base = node.func.value.id
                    attr = node.func.attr
                    if base in imported:
                        bname, bobj = imported[base]
                        if hasattr(bobj, attr):
                            target_name = f"{bname}.{attr}"
                            target = getattr(bobj, attr)
                    elif base == "self" and current_cls is not None:
                        if hasattr(current_cls, attr):
                            raw_attr = getattr(current_cls, attr)
                            if callable(raw_attr):
                                # Check unbound method with a placeholder self argument
                                if not any(isinstance(a, ast.Starred) for a in node.args) and not any(
                                    kw.arg is None for kw in node.keywords
                                ):
                                    try:
                                        sig = inspect.signature(raw_attr)
                                        is_static = isinstance(
                                            inspect.getattr_static(current_cls, attr), staticmethod
                                        )
                                        is_cls = isinstance(
                                            inspect.getattr_static(current_cls, attr), classmethod
                                        )
                                        extra = 0 if (is_static or is_cls) else 1
                                        pos = [object() for _ in range(extra + len(node.args))]
                                        kw = {k.arg: object() for k in node.keywords if k.arg is not None}
                                        sig.bind(*pos, **kw)
                                        checked += 1
                                    except TypeError as exc:
                                        errors.append(
                                            f"{rel}:{node.lineno} -> {current_cls.__name__}.{attr}: {exc}"
                                        )
                                    except ValueError:
                                        pass
                if target is not None:
                    if _check_call_binding(node, target, target_name, rel, errors):
                        checked += 1

            for child in ast.iter_child_nodes(node):
                _visit_calls(child, current_cls)

        _visit_calls(tree, None)

    assert checked >= 500, f"Expected to check many service calls, only checked {checked}"
    assert not errors, "Signature binding mismatches found:\n" + "\n".join(errors)
