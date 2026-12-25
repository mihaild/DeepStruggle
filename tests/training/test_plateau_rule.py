"""tools/scripts/plateau_rule.py: when the rate-drop rule fires, which state it names, and the command it prints."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any, Dict, List

import pytest

from ai.training.train import build_parser
from tools.scripts import plateau_rule as pr

RUN = "E9-A1-R1-S45"


def _report(path: Path, new_m: int, old_m: int, score: float, newer_first: bool = True) -> str:
    a, b = (f"{RUN}@{m - 400}..{m}M" for m in ((new_m, old_m) if newer_first else (old_m, new_m)))
    mean = score / 100 if newer_first else 1 - score / 100
    path.write_text(json.dumps({"matchup": {"agent_a": a, "agent_b": b, "score": {"mean": mean, "se_deals": 0.006}}}))
    return str(path)


@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / f"{RUN}_20261225_000000"
    d.mkdir()
    for m in range(8000, 11201, 80):
        (d / f"resume_{m * 1_000_000 + 53_248}steps.pt").touch()
    rows = [{"total_steps": m * 1_000_000, "lr": 3e-4 if m < 8400 else 1e-4} for m in range(8000, 11201, 10)]
    (d / "training_metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    settings: Dict[str, Any] = {"mup": True, "batch_size": 32768, "lr": 3e-4, "lr_schedule": "cosine", "lr_min": 1e-4,
                                "lr_schedule_start": 4_800_000_000, "lr_schedule_span": 4_800_000_000,
                                "resume_widen": True, "train_steps": 40_000_000_000}
    monkeypatch.setattr(pr, "launch_settings", lambda _: dict(settings))
    return d


def _reads(tmp_path: Path, scores: List[float]) -> List[str]:
    """One read every 800M from 8,000M, every other one with the older average as player a."""
    return [_report(tmp_path / f"r{i}.json", 8800 + 800 * i, 8000 + 800 * i, s, i % 2 == 0) for i, s in enumerate(scores)]


def test_fires_and_names_the_state_before_the_flat_stretch(tmp_path: Path, run_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert pr.main([str(run_dir), *_reads(tmp_path, [53.0, 50.4, 50.9])]) == 0
    out = capsys.readouterr().out
    assert "nothing gained from 8800M to 10400M" in out
    lines = out[out.index("tools/train.py \\\n"):].split("\n\n")[0].splitlines()[1:]
    ns = build_parser().parse_args([t for line in lines[:-2] for t in shlex.split(line.rstrip(" \\"))])
    assert ns.resume == str(run_dir / "resume_8800053248steps.pt")
    assert (ns.lr, ns.lr_schedule, ns.train_steps) == (5e-5, "constant", 8_800_053_248 + 1_600_000_000)
    assert ns.mup and ns.batch_size == 32768 and not ns.resume_widen
    assert out.count("tools/tournament.py") == 2 and "swa_9200-9600M.pt" in out and "swa_10000-10400M.pt" in out


def test_the_factor_and_the_changing_control_rate(tmp_path: Path, run_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert pr.main([str(run_dir), *_reads(tmp_path, [50.0, 50.0]), "--factor", "0.2"]) == 0
    out = capsys.readouterr().out
    assert "--lr 6e-05" in out and "NOTE: the run's own rate went on to 0.0001" in out


@pytest.mark.parametrize("scores", [[50.4, 53.0], [50.4, 53.0, 50.4], [50.4], [50.4, 51.0]])
def test_does_not_fire(tmp_path: Path, run_dir: Path, scores: List[float]) -> None:
    assert pr.main([str(run_dir), *_reads(tmp_path, scores)]) == 1


def test_thresholds_are_arguments(tmp_path: Path, run_dir: Path) -> None:
    reads = _reads(tmp_path, [50.4, 51.5])
    assert pr.main([str(run_dir), *reads, "--min-gain", "2"]) == 0
    assert pr.main([str(run_dir), *reads, "--min-gain", "2", "--reads", "3"]) == 1


def test_refuses_reads_that_do_not_support_an_answer(tmp_path: Path, run_dir: Path) -> None:
    uneven = [_report(tmp_path / "a.json", 8800, 8000, 50.0), _report(tmp_path / "b.json", 9200, 8800, 50.0)]
    gap = [_report(tmp_path / "c.json", 8800, 8000, 50.0), _report(tmp_path / "d.json", 10400, 9600, 50.0)]
    no_state = [_report(tmp_path / "e.json", 4800, 4000, 50.0), _report(tmp_path / "f.json", 5600, 4800, 50.0)]
    for reports in (uneven, gap, no_state):
        assert pr.main([str(run_dir), *reports]) == 2
    other = json.loads(Path(uneven[0]).read_text())
    other["matchup"]["agent_b"] = "E9-A2-R1-S45@7600..8000M"
    with pytest.raises(ValueError, match="not a weight average of"):
        pr.parse_read(other, RUN)


def test_a_branch_whose_average_starts_at_its_branch_step() -> None:
    label = "E9-A1-R1-S45@8000M+R2"
    m = {"agent_a": f"{label}@8400..8800M", "agent_b": f"{label}@8000..8400M", "score": {"mean": 0.51, "se_deals": 0.006}}
    assert pr.parse_read({"matchup": m}, label).score == pytest.approx(51.0)
