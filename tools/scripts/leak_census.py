#!/usr/bin/env python3
"""A searched-leak census (tools/search_bank.py, tools/README.md section 7e) as one resumable command.

    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/leak_census.py start --dir data/reports/r185_census \\
        --name r185 --model '<the network .pt, as a path in the Hugging Face repo>' \\
        --player rollout:4:64:4:z2:earlier:own:keyed:aligned:box4:race16 --player-id '<its leaderboard player id>'
    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/leak_census.py run --dir data/reports/r185_census
    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/leak_census.py status --dir data/reports/r185_census

`run` plays every stage still to do, in order, and can be stopped and relaunched at any point:

    annotate (CI) -> select -> screen-select -> screen (CI) -> confirm-select -> confirm (CI) -> leak -> report

A CI stage publishes its input as a pre-release (the workflow reads `bank.jsonl.gz` from it), dispatches
`.github/workflows/search_bank.yml` with `gh`, waits, re-runs failed jobs up to `--max-reruns` times, downloads
the newest pooled artifact and checks it: every part received, on the census's commit, and for playouts every
input row's every move scored. A local stage is `tools/search_bank.py` in this process, and `report` is
`tools/scripts/checkpoint_report.py --games 0 --leak` for `--player-id` (skipped without one).

**One commit for the whole census.** Every CI stage runs on the tag `leak-census-<name>`, created at `--sha`
(default: the repository's main when the census starts), so a push to main mid-census cannot change the engine
between stages. The local stages run on this checkout: `run` warns when its engine or bindings sources differ
from that commit's.

**State** is `<dir>/census.json`, saved after every step: the configuration, and per stage whether it is done
and, for a CI stage, its release, the time it was dispatched, its run, its re-runs and the artifact taken. A run
dispatched just before a stop is found again by its commit and time rather than dispatched twice; a stage done
by hand is recorded with `adopt` (its outputs must exist). Needs `gh`, logged in with write access to the
repository (tags, releases, dispatch).
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import gzip
import io
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tools.search_bank import main as search_bank_main  # noqa: E402  (after the path fix-up above)

WORKFLOW = "search_bank.yml"
STAGES = ("annotate", "select", "screen-select", "screen", "confirm-select", "confirm", "leak", "report")
#: A run's creation time may read a little before the dispatch time this machine recorded (clock skew).
CLOCK_SLACK = dt.timedelta(minutes=2)
#: How long a dispatched run may take to be listed before the dispatch is taken to have failed.
LIST_TIMEOUT = dt.timedelta(minutes=10)


@dataclass(frozen=True)
class CiStage:
    workflow_stage: str          # search_bank.py's stage the workflow runs
    input: Optional[str]         # the file published as the release's bank.jsonl.gz (None: no release)
    out: str                     # the pooled artifact's output, relative to the census directory


CI_STAGES: Dict[str, CiStage] = {
    "annotate": CiStage("annotate", None, "annotate/annotate.jsonl.gz"),
    "screen": CiStage("playouts", "screen_input/bank.jsonl.gz", "screen/playouts.jsonl.gz"),
    "confirm": CiStage("playouts", "confirm_input/bank.jsonl.gz", "confirm/playouts.jsonl.gz"),
}
#: Each local stage's output, relative to the census directory (what `adopt` requires to exist).
LOCAL_OUT: Dict[str, str] = {
    "select": "bank.jsonl.gz",
    "screen-select": "screen_input/bank.jsonl.gz",
    "confirm-select": "confirm_input/bank.jsonl.gz",
    "leak": "leak.md.json",
    "report": "leak.md.json",
}


def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)


def parse_time(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


class Hub(Protocol):
    """What the census needs from GitHub (`GhHub` through the `gh` CLI; tests pass a fake)."""

    def head_sha(self, ref: str) -> str: ...
    def ensure_tag(self, tag: str, sha: str) -> None: ...
    def ensure_release(self, tag: str, path: str) -> None: ...
    def dispatch(self, ref: str, fields: Dict[str, str]) -> None: ...
    def runs(self) -> List[Dict[str, Any]]: ...
    def run(self, run_id: int) -> Dict[str, Any]: ...
    def rerun_failed(self, run_id: int) -> None: ...
    def artifacts(self, run_id: int) -> List[Dict[str, Any]]: ...
    def download(self, artifact_id: int) -> bytes: ...


class GhHub:
    """`Hub` through the `gh` CLI. Each call is retried, since a census outlives any one network blip."""

    def __init__(self, repo: str) -> None:
        self.repo = repo

    def _gh(self, args: Sequence[str], missing_ok: bool = False) -> Optional[bytes]:
        err = ""
        for attempt in range(5):
            p = subprocess.run(["gh", *args], capture_output=True)
            if p.returncode == 0:
                return p.stdout
            err = p.stderr.decode(errors="replace").strip()
            if missing_ok and ("404" in err or "not found" in err.lower()):
                return None
            print(f"gh {' '.join(args[:3])}: {err[:300]}", file=sys.stderr, flush=True)
            time.sleep(20 * (attempt + 1))
        raise SystemExit(f"gh {' '.join(args)} kept failing: {err[:500]}")

    def _json(self, args: Sequence[str]) -> Any:
        out = self._gh(args)
        return json.loads((out or b"null").decode())

    def head_sha(self, ref: str) -> str:
        return str(self._json(["api", f"repos/{self.repo}/commits/{ref}"])["sha"])

    def ensure_tag(self, tag: str, sha: str) -> None:
        got = self._gh(["api", f"repos/{self.repo}/git/ref/tags/{tag}"], missing_ok=True)
        if got is None:
            self._gh(["api", "-X", "POST", f"repos/{self.repo}/git/refs", "-f", f"ref=refs/tags/{tag}", "-f", f"sha={sha}"])
            return
        at = json.loads(got.decode())["object"]["sha"]
        if at != sha:
            raise SystemExit(f"tag {tag} exists at {at[:12]}, not at the census's commit {sha[:12]}")

    def ensure_release(self, tag: str, path: str) -> None:
        got = self._gh(["release", "view", tag, "-R", self.repo, "--json", "assets"], missing_ok=True)
        size = os.path.getsize(path)
        if got is None:
            self._gh(["release", "create", tag, path, "-R", self.repo, "--prerelease", "--title", tag,
                      "--notes", "Input of a searched-leak census stage (tools/scripts/leak_census.py)."])
            return
        assets = {a["name"]: a["size"] for a in json.loads(got.decode())["assets"]}
        if assets.get("bank.jsonl.gz") != size:
            raise SystemExit(f"release {tag} exists without this {path} as bank.jsonl.gz ({size} bytes; it has "
                             f"{assets}): delete the release or name another one")

    def dispatch(self, ref: str, fields: Dict[str, str]) -> None:
        args = ["workflow", "run", WORKFLOW, "-R", self.repo, "--ref", ref]
        for k, v in fields.items():
            args += ["-f", f"{k}={v}"]
        self._gh(args)

    def runs(self) -> List[Dict[str, Any]]:
        return list(self._json(["run", "list", "-R", self.repo, "--workflow", WORKFLOW, "--event", "workflow_dispatch",
                                "--limit", "50", "--json", "databaseId,headSha,createdAt,status,conclusion,url"]))

    def run(self, run_id: int) -> Dict[str, Any]:
        return dict(self._json(["run", "view", str(run_id), "-R", self.repo, "--json", "status,conclusion,jobs,url"]))

    def rerun_failed(self, run_id: int) -> None:
        self._gh(["run", "rerun", str(run_id), "-R", self.repo, "--failed"])

    def artifacts(self, run_id: int) -> List[Dict[str, Any]]:
        out = self._gh(["api", "--paginate", f"repos/{self.repo}/actions/runs/{run_id}/artifacts?per_page=100",
                        "--jq", ".artifacts[] | {id, name, created_at, expired}"]) or b""
        return [json.loads(line) for line in out.decode().splitlines() if line.strip()]

    def download(self, artifact_id: int) -> bytes:
        return self._gh(["api", f"repos/{self.repo}/actions/artifacts/{artifact_id}/zip"]) or b""


def read_provenance(text: str) -> Dict[str, Any]:
    """The pooled artifact's provenance.txt: its commit, the parts it was split into and received, its rows."""
    commit = re.search(r"^commit: (\S+)", text, re.M)
    parts = re.search(r"^runners: (\d+) \(parts received: (\d+)\)", text, re.M)
    rows = re.search(r"^rows: (\d+)", text, re.M)
    return {"commit": commit.group(1) if commit else None,
            "split": int(parts.group(1)) if parts else None,
            "received": int(parts.group(2)) if parts else None,
            "rows": int(rows.group(1)) if rows else None}


def playouts_cover(inputs: str, playouts: str) -> Optional[str]:
    """Why `playouts` does not score every move of every row of `inputs` that plays out, or None."""
    want: Dict[str, set] = {}
    with gzip.open(inputs, "rt") as f:
        for line in f:
            r = json.loads(line)
            if len(r["pmoves"]) >= 2:
                want[r["id"]] = {str(int(m)) for m in r["pmoves"]}
    got: Dict[str, set] = {}
    with gzip.open(playouts, "rt") as f:
        for line in f:
            r = json.loads(line)
            got.setdefault(r["id"], set()).update(r["scores"])
    missing = [i for i in want if i not in got]
    short = [i for i in want if i in got and not want[i] <= got[i]]
    if missing or short:
        return f"{len(missing)} of {len(want)} rows not played out, {len(short)} lacking a move"
    return None


def count_rows(path: str) -> int:
    with gzip.open(path, "rt") as f:
        return sum(1 for line in f if line.strip())


def engine_trees_differ(sha: str) -> Optional[str]:
    """Why this checkout's engine and bindings sources may not be the census's commit's, or None when they are."""
    for d in ("engine", "bindings"):
        here = subprocess.run(["git", "rev-parse", f"HEAD:{d}"], capture_output=True, text=True, cwd=_ROOT)
        there = subprocess.run(["git", "rev-parse", f"{sha}:{d}"], capture_output=True, text=True, cwd=_ROOT)
        if there.returncode != 0:
            return f"the census's commit {sha[:12]} is not in this checkout (git fetch it to compare)"
        if here.stdout != there.stdout:
            return f"{d}/ at HEAD differs from the census's commit {sha[:12]}"
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "engine", "bindings"], cwd=_ROOT)
    return "engine/ or bindings/ has uncommitted changes" if dirty.returncode != 0 else None


class Census:
    """The census in `<dir>/census.json`, and the step that moves it on."""

    def __init__(self, directory: str, hub: Hub, search_bank: Callable[[Sequence[str]], int] = search_bank_main,
                 report: Optional[Callable[[List[str]], int]] = None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], dt.datetime] = now_utc, log: Callable[[str], None] = print) -> None:
        self.dir = directory
        self.hub = hub
        self.search_bank = search_bank
        self.report = report or self._report_subprocess
        self.sleep = sleep
        self.clock = clock
        self.log = log
        self.path = os.path.join(directory, "census.json")
        with open(self.path) as f:
            self.state: Dict[str, Any] = json.load(f)
        self.cfg: Dict[str, Any] = self.state["config"]

    # --- state ------------------------------------------------------------------------------------------------------

    def save(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=1)
        os.replace(tmp, self.path)

    def stage(self, name: str) -> Dict[str, Any]:
        return self.state["stages"].setdefault(name, {"done": False})

    def file(self, rel: str) -> str:
        return os.path.join(self.dir, rel)

    def say(self, msg: str) -> None:
        self.log(f"[{self.clock().strftime('%Y-%m-%d %H:%M:%S')}Z] {msg}")

    # --- the loop ---------------------------------------------------------------------------------------------------

    def run_all(self, poll: float, max_reruns: int) -> None:
        for name in STAGES:
            st = self.stage(name)
            if st["done"]:
                continue
            if name == "report" and not self.cfg.get("player_id"):
                st.update(done=True, skipped="no --player-id")
                self.save()
                continue
            self.say(f"{name}: starting")
            if name in CI_STAGES:
                self.ci_stage(name, poll, max_reruns)
            else:
                self.local_stage(name)
            st["done"] = True
            st["finished_at"] = self.clock().isoformat()
            self.save()
            self.say(f"{name}: done")
        self.say(f"census complete: {self.file('leak.md')}")

    # --- CI ---------------------------------------------------------------------------------------------------------

    def ci_fields(self, name: str, release: Optional[str]) -> Dict[str, str]:
        c = self.cfg
        if name == "annotate":
            args = f"--games {c['games']} --player {c['player']}" + ("" if c["sample"] == 8 else f" --sample {c['sample']}")
        elif name == "screen":
            args = f"--pairs {c['screen_pairs']} --seed 0"
        else:
            args = f"--pairs {c['confirm_pairs']} --seed 1"
        fields = {"stage": CI_STAGES[name].workflow_stage, "model": c["model"], "runners": str(c["runners"][name]),
                  "args": args, "hf_repo": c["hf_repo"]}
        if release:
            fields["release"] = release
        return fields

    def find_run(self, after: dt.datetime) -> Optional[int]:
        claimed = {s.get("run") for s in self.state["stages"].values()}
        found = [r for r in self.hub.runs()
                 if r["headSha"] == self.cfg["sha"] and parse_time(r["createdAt"]) >= after - CLOCK_SLACK
                 and r["databaseId"] not in claimed]
        if not found:
            return None
        return int(min(found, key=lambda r: parse_time(r["createdAt"]))["databaseId"])

    def ci_stage(self, name: str, poll: float, max_reruns: int) -> None:
        spec, st = CI_STAGES[name], self.stage(name)
        if not self.state.get("tag_ready"):
            self.hub.ensure_tag(self.cfg["tag"], self.cfg["sha"])
            self.state["tag_ready"] = True
            self.save()
        if spec.input and not st.get("release"):
            st["release"] = f"{self.cfg['tag']}-{name}"
            self.save()
        if spec.input:
            self.hub.ensure_release(st["release"], self.file(spec.input))
        while st.get("run") is None:
            if st.get("dispatched_at"):
                st["run"] = self.find_run(parse_time(st["dispatched_at"]))
                if st["run"] is not None:
                    self.say(f"{name}: run {st['run']} (dispatched {st['dispatched_at']})")
                    self.save()
                    break
                if self.clock() - parse_time(st["dispatched_at"]) < LIST_TIMEOUT:
                    self.sleep(min(poll, 15.0))
                    continue
                self.say(f"{name}: no run listed {LIST_TIMEOUT} after the dispatch; dispatching again")
            st["dispatched_at"] = self.clock().isoformat()
            self.save()
            self.hub.dispatch(self.cfg["tag"], self.ci_fields(name, st.get("release")))
            self.say(f"{name}: dispatched on {self.cfg['tag']} ({self.cfg['sha'][:12]})")
        self.wait(name, st, poll, max_reruns)
        self.take_artifact(name, st)

    def wait(self, name: str, st: Dict[str, Any], poll: float, max_reruns: int) -> None:
        last = ""
        while True:
            info = self.hub.run(int(st["run"]))
            jobs = info.get("jobs") or []
            if info["status"] != "completed":
                done = sum(1 for j in jobs if j.get("status") == "completed")
                line = f"{name}: run {st['run']} {info['status']}, {done}/{len(jobs)} jobs completed"
                if line != last:
                    self.say(line)
                    last = line
                self.sleep(poll)
                continue
            if info["conclusion"] == "success":
                return
            failed = [j.get("name", "?") for j in jobs if j.get("conclusion") not in ("success", "skipped")]
            if st.get("reruns", 0) >= max_reruns:
                raise SystemExit(f"{name}: run {st['run']} ended {info['conclusion']} after {st.get('reruns', 0)} "
                                 f"re-runs ({len(failed)} jobs: {failed[:5]}); {info.get('url', '')}\nre-run it by hand "
                                 "(or fix the cause) and relaunch: the census waits on the same run")
            st["reruns"] = st.get("reruns", 0) + 1
            self.save()
            self.say(f"{name}: run {st['run']} {info['conclusion']} ({len(failed)} jobs failed); re-running the failed "
                     f"jobs ({st['reruns']} of {max_reruns})")
            self.hub.rerun_failed(int(st["run"]))
            self.sleep(poll)

    def take_artifact(self, name: str, st: Dict[str, Any]) -> None:
        spec = CI_STAGES[name]
        want = f"search-bank-{st['run']}"
        pooled = [a for a in self.hub.artifacts(int(st["run"])) if a["name"] == want and not a.get("expired")]
        if not pooled:
            raise SystemExit(f"{name}: run {st['run']} has no artifact {want} (expired, or the pooling job failed)")
        art = max(pooled, key=lambda a: parse_time(a["created_at"]))
        out_dir = os.path.dirname(self.file(spec.out))
        os.makedirs(out_dir, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(self.hub.download(int(art["id"])))) as z:
            z.extractall(out_dir)
        with open(os.path.join(out_dir, "provenance.txt")) as f:
            prov = read_provenance(f.read())
        problems = []
        if prov["commit"] != self.cfg["sha"]:
            problems.append(f"ran on {prov['commit']}, not the census's {self.cfg['sha']}")
        if prov["received"] != self.cfg["runners"][name] or prov["split"] != self.cfg["runners"][name]:
            problems.append(f"{prov['received']} of {prov['split']} parts received, {self.cfg['runners'][name]} wanted")
        if not os.path.exists(self.file(spec.out)):
            problems.append(f"no {spec.out} in the artifact")
        elif spec.input:
            gap = playouts_cover(self.file(spec.input), self.file(spec.out))
            if gap:
                problems.append(gap)
        if problems:
            raise SystemExit(f"{name}: artifact {art['id']} of run {st['run']}: " + "; ".join(problems))
        st.update(artifact=int(art["id"]), rows=prov["rows"])
        self.save()

    # --- local ------------------------------------------------------------------------------------------------------

    def decisions_per_game(self) -> float:
        return count_rows(self.file(CI_STAGES["annotate"].out)) * self.cfg["sample"] / self.cfg["games"]

    def local_stage(self, name: str) -> None:
        c = self.cfg
        reason = engine_trees_differ(c["sha"])
        if reason:
            self.say(f"warning: {reason}; the local stages read positions with this checkout's engine")
        os.makedirs(os.path.dirname(self.file(LOCAL_OUT[name])) or self.dir, exist_ok=True)
        if name == "select":
            argv = ["select", "--annotated", self.file("annotate/annotate.jsonl.gz"), "--size", str(c["size"]),
                    "--control", str(c["control"]), "--seed", "0", "--out", self.file("bank.jsonl.gz")]
        elif name == "screen-select":
            argv = ["screen-select", "--bank", self.file("bank.jsonl.gz"), "--out", self.file("screen_input/bank.jsonl.gz")]
        elif name == "confirm-select":
            argv = ["confirm-select", "--screen-input", self.file("screen_input/bank.jsonl.gz"),
                    "--playouts", self.file("screen/playouts.jsonl.gz"), "--z", str(c["z"]), "--floor", str(c["floor"]),
                    "--out", self.file("confirm_input/bank.jsonl.gz")]
        elif name == "leak":
            argv = ["leak", "--bank", self.file("bank.jsonl.gz"), "--playouts-input", self.file("confirm_input/bank.jsonl.gz"),
                    "--playouts", self.file("confirm/playouts.jsonl.gz"), "--screen", self.file("screen/playouts.jsonl.gz"),
                    "--large", "0", "--decisions-per-game", f"{self.decisions_per_game():.4f}",
                    "--annotate-meta", self.file("annotate/annotate.meta.json"), "--out", self.file("leak.md")]
        else:   # report
            code = self.report(["--players", c["player_id"], "--games", "0", "--leak", self.file("leak.md.json")])
            if code:
                raise SystemExit(f"report: checkpoint_report.py exited {code}")
            return
        code = self.search_bank(argv)
        if code:
            raise SystemExit(f"{name}: search_bank.py {argv[0]} exited {code}")

    @staticmethod
    def _report_subprocess(args: List[str]) -> int:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([_ROOT, os.path.join(_ROOT, "build", "release")]))
        return subprocess.run([sys.executable, os.path.join(_ROOT, "tools", "scripts", "checkpoint_report.py"), *args],
                              cwd=_ROOT, env=env).returncode


def start(a: argparse.Namespace, hub: Hub) -> int:
    path = os.path.join(a.dir, "census.json")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: `run` continues it")
    runners = dict(item.split("=") for item in a.runners.split(","))
    sha = a.sha or hub.head_sha("main")
    if len(sha) < 40:
        sha = hub.head_sha(sha)
    cfg = {"repo": a.repo, "hf_repo": a.hf_repo, "name": a.name, "tag": f"leak-census-{a.name}", "sha": sha,
           "model": a.model, "player": a.player, "player_id": a.player_id, "games": a.games, "sample": a.sample,
           "size": a.size, "control": a.control, "screen_pairs": a.screen_pairs, "confirm_pairs": a.confirm_pairs,
           "z": a.z, "floor": a.floor, "runners": {k: int(runners[k]) for k in CI_STAGES}}
    os.makedirs(a.dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"config": cfg, "stages": {s: {"done": False} for s in STAGES}}, f, indent=1)
    print(f"{path}: census {a.name} on {sha[:12]} (tag {cfg['tag']}); `run --dir {a.dir}` plays it")
    return 0


def adopt(c: Census, name: str, run: Optional[int], release: Optional[str]) -> None:
    out = CI_STAGES[name].out if name in CI_STAGES else LOCAL_OUT[name]
    if not os.path.exists(c.file(out)):
        raise SystemExit(f"{name}: no {out} in {c.dir}, so nothing to adopt")
    st = c.stage(name)
    st.update(done=True, adopted=True, finished_at=c.clock().isoformat())
    if run is not None:
        st["run"] = run
    if release is not None:
        st["release"] = release
    c.save()
    print(f"{name}: adopted ({out})")


def status(c: Census) -> None:
    cfg = c.cfg
    print(f"census {cfg['name']}: {cfg['model']} as {cfg['player']}, on {cfg['sha'][:12]} (tag {cfg['tag']})")
    for name in STAGES:
        st = c.stage(name)
        extra = " ".join(f"{k}={st[k]}" for k in ("run", "release", "reruns", "artifact", "rows", "skipped") if k in st)
        print(f"  {'done' if st['done'] else 'todo':4}  {name:15} {extra}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="write <dir>/census.json: the census's configuration and commit")
    s.add_argument("--dir", required=True)
    s.add_argument("--name", required=True, help="short and unique: names the tag leak-census-<name> and the releases")
    s.add_argument("--model", required=True, help="the network's .pt as a path in the Hugging Face repo")
    s.add_argument("--player", required=True, help="the searched player, without its checkpoint (rollout:...)")
    s.add_argument("--player-id", default=None, help="its leaderboard player id: the report stage (none: skipped)")
    s.add_argument("--repo", default="mihaild/DeepStruggle")
    s.add_argument("--hf-repo", default="mihaild/deepstruggle")
    s.add_argument("--sha", default=None, help="the commit every CI stage runs on (default: main's head now)")
    s.add_argument("--games", type=int, default=1500)
    s.add_argument("--sample", type=int, default=8)
    s.add_argument("--size", type=int, default=8000)
    s.add_argument("--control", type=int, default=2000)
    s.add_argument("--screen-pairs", type=int, default=512)
    s.add_argument("--confirm-pairs", type=int, default=2048)
    s.add_argument("--z", type=float, default=1.5)
    s.add_argument("--floor", type=float, default=0.01)
    s.add_argument("--runners", default="annotate=60,screen=100,confirm=30",
                   help="parts per CI stage (20 run at a time on a free public repository)")
    r = sub.add_parser("run", help="play every stage still to do; relaunch to continue")
    r.add_argument("--dir", required=True)
    r.add_argument("--poll", type=float, default=120.0, help="seconds between looks at a CI run")
    r.add_argument("--max-reruns", type=int, default=3, help="re-runs of a CI run's failed jobs before stopping")
    st = sub.add_parser("status", help="each stage, done or not, with its run, release and artifact")
    st.add_argument("--dir", required=True)
    ad = sub.add_parser("adopt", help="record a stage done by hand (its outputs must be in --dir)")
    ad.add_argument("--dir", required=True)
    ad.add_argument("--stage", required=True, choices=STAGES)
    ad.add_argument("--run", type=int, default=None, help="the CI run that made it")
    ad.add_argument("--release", default=None, help="the release that held its input")
    a = ap.parse_args(argv)

    if a.cmd == "start":
        return start(a, GhHub(a.repo))
    with open(os.path.join(a.dir, "census.json")) as f:
        repo = json.load(f)["config"]["repo"]
    census = Census(a.dir, GhHub(repo))
    if a.cmd == "status":
        status(census)
        return 0
    if a.cmd == "adopt":
        adopt(census, a.stage, a.run, a.release)
        return 0
    with open(os.path.join(a.dir, "census.lock"), "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another `run` holds {a.dir}/census.lock")
        census.run_all(a.poll, a.max_reruns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
