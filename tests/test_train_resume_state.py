"""Regression tests for the end-of-run resume-state crash after TE freeze.

A 10-epoch run finished and saved its LoRAs, then crashed with
``KeyError: <param id>`` inside ``save_resume_state`` -> ``optimizer.state_dict()``.
The TE freeze had emptied the TE optimizer param group while the TE tensors stayed in
``optimizer.state``.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from app.services import native_train_worker as ntw  # noqa: E402

WORKER_SRC = Path(ntw.__file__).read_text(encoding="utf-8")


def _make(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    unet = [nn.Parameter(torch.randn(4, 4, generator=g)), nn.Parameter(torch.randn(4, 2, generator=g))]
    te = [nn.Parameter(torch.randn(3, 3, generator=g)), nn.Parameter(torch.randn(3, 1, generator=g))]
    opt = torch.optim.AdamW(
        [{"params": unet, "lr": 1e-4}, {"params": te, "lr": 5e-5}],
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )
    stage = {"freeze_te": False}
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        [lambda s: 1.0, lambda s: 0.0 if stage["freeze_te"] else 1.0],
    )
    return unet, te, opt, sched, stage


def _step(params, opt, sched) -> None:
    for p in params:
        if p.requires_grad:
            p.grad = torch.ones_like(p) * 0.01
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)


def _freeze(te, stage) -> None:
    """Same sequence as the TE-freeze transition in run_training."""
    stage["freeze_te"] = True
    for p in te:
        p.requires_grad_(False)
        p.grad = None
    ntw.clear_frozen_te_grads(te)


def _save_resume(path: Path, opt, sched, next_epoch: int, step_num: int) -> None:
    """Mirror of the payload written by run_training.save_resume_state."""
    tmp = path.with_suffix(".part")
    torch.save(
        {
            "lora_weights": {},
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "next_epoch": next_epoch,
            "global_step": step_num,
        },
        tmp,
    )
    tmp.replace(path)


def test_worker_no_longer_empties_te_param_group() -> None:
    assert 'optimizer.param_groups[idx_g]["params"] = []' not in WORKER_SRC
    assert "clear_frozen_te_grads(te_params)" in WORKER_SRC
    # save_resume_state still serializes the live optimizer + scheduler.
    assert '"optimizer": optimizer.state_dict()' in WORKER_SRC
    assert '"scheduler": lr_scheduler.state_dict()' in WORKER_SRC


def test_old_behavior_reproduces_keyerror() -> None:
    unet, te, opt, sched, stage = _make()
    for _ in range(3):
        _step(unet + te, opt, sched)
    _freeze(te, stage)
    opt.param_groups[1]["params"] = []  # the old TE-freeze detach
    for _ in range(2):
        _step(unet, opt, sched)
    with pytest.raises(KeyError):
        opt.state_dict()


def test_freeze_then_mid_and_end_of_run_saves_and_reload(tmp_path: Path) -> None:
    unet, te, opt, sched, stage = _make()
    for _ in range(3):
        _step(unet + te, opt, sched)

    # Pre-freeze save (e.g. early stop before the TE freeze).
    pre = tmp_path / "pre.pt"
    _save_resume(pre, opt, sched, 2, 3)
    pre_state = [opt.state[p]["exp_avg"].clone() for p in unet + te]

    _freeze(te, stage)
    te_before = [p.detach().clone() for p in te]
    te_state_before = [copy.deepcopy(opt.state[p]) for p in te]
    unet_before = [p.detach().clone() for p in unet]
    for _ in range(4):
        _step(unet, opt, sched)

    # Frozen TE weights and their optimizer moments are untouched by later steps.
    for p, b in zip(te, te_before):
        assert torch.equal(p.detach(), b)
    for p, st in zip(te, te_state_before):
        assert torch.equal(opt.state[p]["exp_avg"], st["exp_avg"])
    assert any(not torch.equal(p.detach(), b) for p, b in zip(unet, unet_before))

    # Groups stay aligned with the scheduler and TE params stay registered.
    assert len(opt.param_groups) == len(sched.lr_lambdas) == 2
    assert len(opt.param_groups[1]["params"]) == len(te)
    assert all(p in opt.state for p in te)

    # Mid-run (early stop) and end-of-run (epochs + 1) saves.
    mid = tmp_path / "mid.pt"
    _save_resume(mid, opt, sched, 6, 7)
    end = tmp_path / "resume_state.pt"
    _save_resume(end, opt, sched, 11, 10)

    saved_sched_epoch = sched.last_epoch
    # Compare each reload against the optimizer state as it was when that file was saved.
    expected_at_save = {
        pre: pre_state,
    }
    for path, next_epoch in ((pre, 2), (mid, 6), (end, 11)):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        assert ckpt["next_epoch"] == next_epoch
        assert [len(g["params"]) for g in ckpt["optimizer"]["param_groups"]] == [2, 2]
        assert len(ckpt["optimizer"]["state"]) == 4

        u2, t2, opt2, sched2, stage2 = _make(seed=99)
        opt2.load_state_dict(ckpt["optimizer"])  # must not raise ValueError / KeyError
        sched2.load_state_dict(ckpt["scheduler"])
        assert len(opt2.param_groups) == len(sched2.lr_lambdas)
        assert sched2.last_epoch == ckpt["scheduler"]["last_epoch"]
        if path != pre:
            assert sched2.last_epoch == saved_sched_epoch

        expected = expected_at_save.get(path)
        if expected is None:
            expected = [opt.state[p]["exp_avg"] for p in unet + te]
        for a, e in zip(u2 + t2, expected):
            assert torch.equal(opt2.state[a]["exp_avg"], e)

        # Continue after resuming: re-apply the freeze when resuming post-freeze, step, save again.
        if path != pre:
            _freeze(t2, stage2)
            _step(u2, opt2, sched2)
        else:
            _step(u2 + t2, opt2, sched2)
        again = tmp_path / f"again-{next_epoch}.pt"
        _save_resume(again, opt2, sched2, next_epoch + 1, 0)
        assert again.is_file()


def test_repeated_freeze_save_cycles(tmp_path: Path) -> None:
    unet, te, opt, sched, stage = _make()
    for run in range(4):
        if run == 1:
            _freeze(te, stage)
        _step(unet if stage["freeze_te"] else unet + te, opt, sched)
        path = tmp_path / f"r{run}.pt"
        _save_resume(path, opt, sched, run + 2, run + 1)
        ckpt = torch.load(path, weights_only=False)
        _, _, o2, s2, _ = _make(seed=5)
        o2.load_state_dict(ckpt["optimizer"])
        s2.load_state_dict(ckpt["scheduler"])
        assert [len(g["params"]) for g in o2.param_groups] == [2, 2]
