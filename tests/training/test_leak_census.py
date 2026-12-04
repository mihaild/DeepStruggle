"""The searched-leak census driver (tools/scripts/leak_census.py) against a fake GitHub: every stage in order on
one pinned commit, a relaunch that finds the run it dispatched instead of dispatching again, failed jobs re-run and
then a stop that a relaunch resumes, the newest pooled artifact taken and checked, and stages adopted by hand."""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

from tools.scripts.leak_census import STAGES, Census, adopt, now_utc, read_provenance, start

SHA = "c" * 40


def _gz(rows: Sequence[Dict[str, Any]]) -> bytes:
    buf = io.BytesIO()
    with gzip.open(buf, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return buf.getvalue()


def _write_gz(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(_gz(rows))


def _zip(files: Dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def _provenance(stage: str, runners: int, received: int, rows: int, sha: str = SHA) -> bytes:
    """As .github/workflows/search_bank.yml's pool job writes it."""
    return (f"commit: {sha}\nstage: {stage}  args: x\nmodel: m (template t)  release: r\n"
            f"runners: {runners} (parts received: {received})\nrows: {rows}\n").encode()


class FakeHub:
    """GitHub as the census sees it. A dispatched run passes after one look unless `outcomes` says otherwise."""

    def __init__(self) -> None:
        self.dispatched: List[Tuple[str, Dict[str, str]]] = []
        self.releases: Dict[str, str] = {}
        self.tags: Dict[str, str] = {}
        self.listed: List[Dict[str, Any]] = []
        self.outcomes: Dict[int, List[Tuple[str, Optional[str]]]] = {}
        self.reruns: List[int] = []
        self.arts: Dict[int, List[Dict[str, Any]]] = {}
        self.blobs: Dict[int, bytes] = {}
        self.fail_first: Dict[str, int] = {}      # workflow stage -> times its run fails before passing

    def head_sha(self, ref: str) -> str:
        return SHA

    def ensure_tag(self, tag: str, sha: str) -> None:
        self.tags[tag] = sha

    def ensure_release(self, tag: str, path: str) -> None:
        self.releases[tag] = path

    def dispatch(self, ref: str, fields: Dict[str, str]) -> None:
        rid = 1000 + len(self.dispatched)
        self.dispatched.append((ref, fields))
        self.listed.append({"databaseId": rid, "headSha": SHA, "createdAt": now_utc().isoformat()})
        fails = self.fail_first.get(fields["args"], 0)
        seq: List[Tuple[str, Optional[str]]] = [("in_progress", None)]
        seq += [("completed", "failure")] * min(fails, 1) + [("completed", "success")]
        self.outcomes[rid] = seq
        self.add_artifact(rid, self.artifact_for(fields), received=int(fields["runners"]))

    def artifact_for(self, fields: Dict[str, str]) -> Dict[str, bytes]:
        if fields["stage"] == "annotate":
            return {"annotate.jsonl.gz": _gz([{"row": i} for i in range(30)]), "annotate.meta.json": b"{}"}
        with gzip.open(self.releases[fields["release"]], "rt") as f:
            rows = [json.loads(line) for line in f]
        out = [{"id": r["id"], "pairs": 4, "scores": {str(m): [0.5] for m in r["pmoves"]}} for r in rows
               if len(r["pmoves"]) >= 2]
        return {"playouts.jsonl.gz": _gz(out)}

    def add_artifact(self, rid: int, files: Dict[str, bytes], received: int, minutes: int = 0) -> None:
        aid = 5000 + len(self.blobs)
        stage = "annotate" if "annotate.jsonl.gz" in files else "playouts"
        self.blobs[aid] = _zip({**files, "provenance.txt": _provenance(stage, received, received, 30)})
        created = (now_utc() + dt.timedelta(minutes=minutes)).isoformat()
        self.arts.setdefault(rid, []).append({"id": aid, "name": f"search-bank-{rid}", "created_at": created,
                                              "expired": False})

    def runs(self) -> List[Dict[str, Any]]:
        return self.listed

    def run(self, run_id: int) -> Dict[str, Any]:
        seq = self.outcomes[run_id]
        status, conclusion = seq.pop(0) if len(seq) > 1 else seq[0]
        return {"status": status, "conclusion": conclusion, "jobs": [{"name": "run (1)", "status": status,
                                                                      "conclusion": conclusion}], "url": "u"}

    def rerun_failed(self, run_id: int) -> None:
        self.reruns.append(run_id)
        self.outcomes[run_id] = [("in_progress", None), ("completed", "success")]

    def artifacts(self, run_id: int) -> List[Dict[str, Any]]:
        return self.arts.get(run_id, [])

    def download(self, artifact_id: int) -> bytes:
        return self.blobs[artifact_id]


class FakeSearchBank:
    """tools/search_bank.py's local stages: each writes its --out (the rows the next stage reads)."""

    def __init__(self) -> None:
        self.calls: List[List[str]] = []

    def __call__(self, argv: Sequence[str]) -> int:
        argv = list(argv)
        self.calls.append(argv)
        out = argv[argv.index("--out") + 1]
        if argv[0] == "select":
            _write_gz(out, [{"id": "r1"}, {"id": "r2"}])
        elif argv[0] == "screen-select":
            _write_gz(out, [{"id": "r1", "pmoves": [3, 5, 9]}, {"id": "r2", "pmoves": [7]}])
        elif argv[0] == "confirm-select":
            _write_gz(out, [{"id": "r1", "pmoves": [3, 5]}, {"id": "r2", "pmoves": [7]}])
        elif argv[0] == "leak":
            Path(out).write_text("# leak\n")
            Path(out + ".json").write_text("{}")
        return 0


def _start(tmp: Path, player_id: Optional[str] = "P~rollout(k=4)") -> str:
    d = str(tmp / "census")
    a = argparse.Namespace(dir=d, name="t1", model="run/swa.pt", player="rollout:4:8:2:z2", player_id=player_id,
                           repo="o/r", hf_repo="o/h", sha=None, games=15, sample=8, size=8000, control=2000,
                           screen_pairs=512, confirm_pairs=2048, z=1.5, floor=0.01,
                           runners="annotate=60,screen=100,confirm=30")
    assert start(a, FakeHub()) == 0
    return d


def _census(d: str, hub: FakeHub, bank: FakeSearchBank, reports: List[List[str]]) -> Census:
    def report(args: List[str]) -> int:
        reports.append(args)
        return 0
    return Census(d, hub, search_bank=bank, report=report, sleep=lambda s: None, log=lambda m: None)


def test_every_stage_runs_in_order_on_the_pinned_commit(tmp_path: Path) -> None:
    d = _start(tmp_path)
    hub, bank, reports = FakeHub(), FakeSearchBank(), []
    c = _census(d, hub, bank, reports)
    c.run_all(poll=0, max_reruns=3)
    assert hub.tags == {"leak-census-t1": SHA}
    assert [ref for ref, _ in hub.dispatched] == ["leak-census-t1"] * 3
    fields = [f for _, f in hub.dispatched]
    assert [(f["stage"], f["runners"], f.get("release")) for f in fields] == [
        ("annotate", "60", None), ("playouts", "100", "leak-census-t1-screen"), ("playouts", "30", "leak-census-t1-confirm")]
    assert fields[0]["args"] == "--games 15 --player rollout:4:8:2:z2"
    assert [f["args"] for f in fields[1:]] == ["--pairs 512 --seed 0", "--pairs 2048 --seed 1"]
    assert hub.releases == {"leak-census-t1-screen": os.path.join(d, "screen_input/bank.jsonl.gz"),
                            "leak-census-t1-confirm": os.path.join(d, "confirm_input/bank.jsonl.gz")}
    assert [a[0] for a in bank.calls] == ["select", "screen-select", "confirm-select", "leak"]
    leak = bank.calls[-1]
    assert leak[leak.index("--decisions-per-game") + 1] == "16.0000"           # 30 annotated rows x 8 / 15 games
    assert leak[leak.index("--annotate-meta") + 1] == os.path.join(d, "annotate/annotate.meta.json")
    assert reports == [["--players", "P~rollout(k=4)", "--games", "0", "--leak", os.path.join(d, "leak.md.json")]]
    state = json.load(open(os.path.join(d, "census.json")))
    assert all(state["stages"][s]["done"] for s in STAGES)
    assert state["stages"]["screen"]["run"] == 1001 and state["stages"]["confirm"]["artifact"] == 5002
    # A finished census does nothing more.
    _census(d, hub, bank, reports).run_all(poll=0, max_reruns=3)
    assert len(hub.dispatched) == 3 and len(bank.calls) == 4


def test_a_relaunch_finds_the_run_it_dispatched(tmp_path: Path) -> None:
    """Stopped between the dispatch and noting its run: the run is found by commit and time, not dispatched again."""
    d = _start(tmp_path, player_id=None)
    hub = FakeHub()
    hub.dispatch("leak-census-t1", {"stage": "annotate", "runners": "60", "args": "a"})
    state = json.load(open(os.path.join(d, "census.json")))
    state["tag_ready"] = True
    state["stages"]["annotate"]["dispatched_at"] = (now_utc() - dt.timedelta(seconds=30)).isoformat()
    json.dump(state, open(os.path.join(d, "census.json"), "w"))
    c = _census(d, hub, FakeSearchBank(), [])
    c.run_all(poll=0, max_reruns=3)
    assert c.stage("annotate")["run"] == 1000
    assert [f["stage"] for _, f in hub.dispatched] == ["annotate", "playouts", "playouts"]    # annotate once
    assert c.stage("report") == {"done": True, "skipped": "no --player-id"}


def test_failed_jobs_are_rerun_and_then_the_census_stops_until_relaunched(tmp_path: Path) -> None:
    d = _start(tmp_path)
    hub = FakeHub()
    hub.fail_first["--pairs 512 --seed 0"] = 1
    c = _census(d, hub, FakeSearchBank(), [])
    c.run_all(poll=0, max_reruns=1)                    # one failure, re-run once, then it passes
    assert hub.reruns == [1001] and c.stage("screen")["reruns"] == 1 and c.stage("leak")["done"]

    d2 = _start(tmp_path / "b")
    hub2 = FakeHub()
    c2 = _census(d2, hub2, FakeSearchBank(), [])
    hub2.dispatch("x", {"stage": "annotate", "runners": "60", "args": "a"})     # claimed below
    hub2.outcomes[1000] = [("completed", "failure")]
    c2.state["tag_ready"] = True
    c2.stage("annotate").update(run=1000, dispatched_at=now_utc().isoformat())
    hub2.rerun_failed = lambda run_id: hub2.reruns.append(run_id)  # type: ignore[method-assign]  # keeps failing
    with pytest.raises(SystemExit, match="re-run it by hand"):
        c2.run_all(poll=0, max_reruns=2)
    assert hub2.reruns == [1000, 1000] and c2.stage("annotate")["reruns"] == 2
    hub2.outcomes[1000] = [("completed", "success")]   # re-run by hand
    _census(d2, hub2, FakeSearchBank(), []).run_all(poll=0, max_reruns=2)
    assert [f["stage"] for _, f in hub2.dispatched].count("annotate") == 1


def test_the_newest_pooled_artifact_is_taken_and_an_incomplete_one_refused(tmp_path: Path) -> None:
    d = _start(tmp_path)
    hub = FakeHub()
    c = _census(d, hub, FakeSearchBank(), [])
    files = {"annotate.jsonl.gz": _gz([{"row": i} for i in range(30)]), "annotate.meta.json": b"{}"}
    hub.listed.append({"databaseId": 1000, "headSha": SHA, "createdAt": now_utc().isoformat()})
    hub.outcomes[1000] = [("completed", "success")]
    hub.add_artifact(1000, files, received=59, minutes=-60)      # the first pooling, a part short
    hub.add_artifact(1000, files, received=60)                   # after the re-run
    c.state["tag_ready"] = True
    c.stage("annotate").update(run=1000, dispatched_at=now_utc().isoformat())
    c.ci_stage("annotate", poll=0, max_reruns=0)
    assert c.stage("annotate")["artifact"] == 5001
    hub.add_artifact(1000, files, received=59, minutes=5)        # a newer, incomplete one
    with pytest.raises(SystemExit, match="59 of 59 parts received, 60 wanted"):
        c.ci_stage("annotate", poll=0, max_reruns=0)


def test_adopt_records_a_stage_done_by_hand_and_needs_its_output(tmp_path: Path) -> None:
    d = _start(tmp_path)
    c = _census(d, FakeHub(), FakeSearchBank(), [])
    with pytest.raises(SystemExit, match="nothing to adopt"):
        adopt(c, "annotate", 47220495614, None)
    _write_gz(os.path.join(d, "annotate/annotate.jsonl.gz"), [{"row": 0}])
    adopt(c, "annotate", 47220495614, None)
    st = json.load(open(os.path.join(d, "census.json")))["stages"]["annotate"]
    assert st["done"] and st["adopted"] and st["run"] == 47220495614


def test_provenance_as_the_workflow_writes_it() -> None:
    text = ("commit: 7c715439cf3b072eaf25da2eed1f619c32cf3166\nstage: playouts  args: --pairs 512 --seed 0\n"
            "model: mihaild/deepstruggle x.pt (template t.pt)  release: r\nrunners: 100 (parts received: 100)\nrows: 8000\n")
    assert read_provenance(text) == {"commit": "7c715439cf3b072eaf25da2eed1f619c32cf3166", "split": 100,
                                     "received": 100, "rows": 8000}
