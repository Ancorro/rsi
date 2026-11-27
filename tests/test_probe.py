import json
import sys
from pathlib import Path

import pytest

REPLICATE = Path(__file__).resolve().parents[1] / "papers" / "weight-space-programming" / "replicate"
sys.path.insert(0, str(REPLICATE))
import probe  # noqa: E402


def test_build_rebuilds_when_edit_changes(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    st = "model.safetensors-00001-of-00001.safetensors"
    (base / st).write_bytes(b"base-weights")
    (base / "config.json").write_text("{}", encoding="utf-8")

    rep = tmp_path / "rep"
    edit_dir = rep / "edits" / "ours"
    edit_dir.mkdir(parents=True)
    (edit_dir / "edit.npz").write_bytes(b"v1")
    (edit_dir / "manifest.json").write_text("{}", encoding="utf-8")

    calls = []

    def fake_run(cmd, check=True):
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"edited")

    monkeypatch.setattr(probe, "HERE", str(rep))
    monkeypatch.setattr(probe, "base_dir", lambda: str(base))
    monkeypatch.setattr(probe.subprocess, "run", fake_run)

    work = tmp_path / "work"
    out = probe.build("ours", str(work))
    assert len(calls) == 1
    assert Path(out, "config.json").exists()

    probe.build("ours", str(work))
    assert len(calls) == 1

    (edit_dir / "edit.npz").write_bytes(b"v2")
    probe.build("ours", str(work))
    assert len(calls) == 2


def test_save_summary_rejects_mismatched_hyperparameters(tmp_path):
    path_s = tmp_path / "summary.json"
    hp = {**probe.SAMPLING, "n_problems_per_set": 30, "samples": 1, "thinking": True}
    probe._save_summary(str(path_s), {"hyperparameters": hp, "results": {"unedited": {"gsm8k": {"acc": 0.1}}}})
    probe._save_summary(str(path_s), {"hyperparameters": hp, "results": {"p50c": {"gsm8k": {"acc": 0.6}}}})
    saved = json.loads(path_s.read_text(encoding="utf-8"))
    assert set(saved["results"]) == {"unedited", "p50c"}

    bad_hp = {**hp, "n_problems_per_set": 50}
    with pytest.raises(ValueError, match="mismatched hyperparameters"):
        probe._save_summary(str(path_s), {"hyperparameters": bad_hp, "results": {"ours": {"gsm8k": {"acc": 0.7}}}})
