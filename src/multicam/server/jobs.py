"""Background job manager: runs the pipeline in a thread with live progress.

Analyses and comparisons share ONE compute lane: a second job waits in
"queued" state (first come, first served) instead of running at the same time.
Two full pipelines on a laptop CPU/iGPU are each more than twice as slow, and
together they can exhaust memory.
"""

import copy
import json
import threading
import time
import traceback
from pathlib import Path

from ..config import PROJECT_ROOT, WORK_ROOT
from ..pipeline import Pipeline

RUNS_DIR = WORK_ROOT / "runs"


class JobManager:
    """Track running and finished pipeline jobs."""

    def __init__(self, workspace):
        self.workspace = workspace
        self.jobs = {}
        self.comparisons = {}
        self.lock = threading.RLock()
        self._lane = threading.Condition()
        self._next_ticket = 0
        self._serving = 0
        RUNS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------- compute lane (one heavy job at a time, FIFO) ----------------
    def _acquire_lane(self, cancel_event=None):
        """Wait for our turn; returns False if cancelled while queued."""
        with self._lane:
            ticket = self._next_ticket
            self._next_ticket += 1
            while self._serving != ticket:
                self._lane.wait(timeout=0.5)
            if cancel_event is not None and cancel_event.is_set():
                self._serving += 1
                self._lane.notify_all()
                return False
            return True

    def _release_lane(self):
        with self._lane:
            self._serving += 1
            self._lane.notify_all()

    def busy(self):
        """True when an analysis or comparison is running or queued."""
        with self.lock:
            jobs_busy = any(j["status"] in ("running", "queued", "paused") for j in self.jobs.values())
            compare_busy = any(c["status"] in ("running", "queued") for c in self.comparisons.values())
            return jobs_busy or compare_busy

    def start_run(self, overrides=None, name=None, targets_override=None, cameras_override=None):
        """Snapshot the workspace and start a pipeline run in a background thread."""
        config = self.workspace.effective_config(overrides)
        cameras = copy.deepcopy(cameras_override if cameras_override is not None else self.workspace.cameras)
        targets = copy.deepcopy(targets_override if targets_override is not None else self.workspace.targets)
        if not cameras:
            raise ValueError("No cameras uploaded. Add at least one video first.")
        run_label = str(name or "").strip()
        if len(run_label) > 100:
            raise ValueError("Analysis name must be 100 characters or fewer.")
        if not run_label:
            run_label = time.strftime("Analysis %Y-%m-%d %H:%M:%S")
        base_id = time.strftime("run_%Y%m%d_%H%M%S")
        with self.lock:
            # Reserve the folder now: a queued job does not create it until it
            # starts, so two clicks in the same second would share one ID.
            run_dir = RUNS_DIR / base_id
            suffix = 1
            while run_dir.exists() or run_dir.name in self.jobs:
                run_dir = RUNS_DIR / f"{base_id}_{suffix}"
                suffix += 1
            run_dir.mkdir(parents=True)
        run_id = run_dir.name
        cancel_event = threading.Event()
        pause_event = threading.Event()
        job = {
            "id": run_id, "name": run_label, "status": "queued" if self.busy() else "running",
            "processed": 0, "total": 0, "progress": 0.0, "error": None,
            "summary": None, "run_dir": str(run_dir), "created": time.time(),
            "cancel_event": cancel_event, "pause_event": pause_event, "config": config,
            "cameras": [{"id": c["id"], "name": c["name"]} for c in cameras],
            "targets": len(targets), "live": None,
        }
        with self.lock:
            self.jobs[run_id] = job

        def progress(processed, total, done=False, info=None):
            with self.lock:
                job["processed"] = processed
                job["total"] = total
                job["progress"] = round(processed / total, 4) if total else 0.0
                if info is not None:
                    job["live"] = info
                    durations = info.get("duration_seconds") or {}
                    marks = info.get("watermark_seconds") or {}
                    # Progress by media time reached: frames skipped by the
                    # motion gate still count as analysed.
                    fractions = [marks.get(k, 0.0) / v for k, v in durations.items() if v]
                    if fractions:
                        job["progress"] = round(min(1.0, sum(fractions) / len(fractions)), 4)

        def worker():
            if not self._acquire_lane(cancel_event):
                with self.lock:
                    job["status"] = "cancelled"
                try:
                    run_dir.rmdir()  # only succeeds if nothing was written
                except OSError:
                    pass
                return
            try:
                with self.lock:
                    job["status"] = "running"
                    job["started"] = time.time()
                # Preview/selection models must not stay resident (each holds
                # its own thread pool / GPU memory) while the analysis runs.
                self.workspace.release_models()
                pipeline = Pipeline(config, cameras, targets=targets, run_dir=run_dir,
                                    progress=progress, cancel_event=cancel_event,
                                    analysis_name=run_label, pause_event=pause_event)
                summary = pipeline.run()
                with self.lock:
                    job["summary"] = summary
                    job["status"] = "cancelled" if cancel_event.is_set() else "done"
                    job["progress"] = 1.0
            except Exception as error:
                with self.lock:
                    job["status"] = "error"
                    job["error"] = f"{error}\n{traceback.format_exc()}"
            finally:
                self._release_lane()

        thread = threading.Thread(target=worker, daemon=True)
        job["thread"] = thread
        thread.start()
        return self.public_job(job)

    def public_job(self, job):
        """Job metadata for the UI (no thread/event objects)."""
        return {key: value for key, value in job.items()
                if key not in ("thread", "cancel_event", "pause_event", "config")}

    def get(self, run_id):
        """Return a live job, or reconstruct status from a finished run folder."""
        with self.lock:
            if run_id in self.jobs:
                return self.public_job(self.jobs[run_id])
        run_dir = RUNS_DIR / run_id
        if not run_dir.exists():
            return None
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        return {"id": run_id, "name": manifest.get("analysis_name") or run_id,
                "status": "done" if summary else "unknown",
                "progress": 1.0 if summary else 0.0, "summary": summary,
                "run_dir": str(run_dir), "error": None}

    def rename(self, run_id, name):
        """Rename a completed analysis in its manifest and live job record."""
        label = str(name or "").strip()
        if not label:
            raise ValueError("Enter a name for this analysis.")
        if len(label) > 100:
            raise ValueError("Analysis name must be 100 characters or fewer.")

        with self.lock:
            job = self.jobs.get(run_id)
            if job and job["status"] in ("running", "queued", "paused"):
                raise ValueError("Wait for the analysis to finish before renaming it.")
            run_dir = Path(job["run_dir"]) if job else RUNS_DIR / run_id
            root = RUNS_DIR.resolve()
            run_dir = run_dir.resolve()
            if run_dir == root or root not in run_dir.parents:
                return None
            manifest_path = run_dir / "manifest.json"
            if not manifest_path.exists():
                return None
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["analysis_name"] = label
            temp_path = manifest_path.with_name("manifest.json.tmp")
            temp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            temp_path.replace(manifest_path)
            if job:
                job["name"] = label
        return {"id": run_id, "name": label}

    def pause(self, run_id, paused=True):
        """Pause or resume a running analysis (resume continues where it stopped)."""
        with self.lock:
            job = self.jobs.get(run_id)
            if not job or job["status"] not in ("running", "paused"):
                return False
            if paused:
                job["pause_event"].set()
                job["status"] = "paused"
            else:
                job["pause_event"].clear()
                job["status"] = "running"
            return True

    def stop(self, run_id):
        """Request cancellation of a running (or paused) job."""
        with self.lock:
            job = self.jobs.get(run_id)
            if job and job["status"] in ("running", "queued", "paused"):
                job["pause_event"].clear()
                job["cancel_event"].set()
                if job["status"] == "queued":
                    job["status"] = "cancelled"
                return True
        return False

    def list_runs(self):
        """List all runs (live jobs first, then folders on disk)."""
        runs = {}
        with self.lock:
            for job in self.jobs.values():
                runs[job["id"]] = self.public_job(job)
        if RUNS_DIR.exists():
            for folder in sorted(RUNS_DIR.iterdir(), reverse=True):
                if folder.is_dir() and folder.name not in runs and (folder / "manifest.json").exists():
                    runs[folder.name] = self.get(folder.name)
        return list(runs.values())

    # ---------------- comparisons ----------------
    def start_comparison(self, experiment_name):
        """Run an experiment YAML over the uploaded cameras in a background thread."""
        import sys
        sys.path.insert(0, str(PROJECT_ROOT))
        import compare as compare_module
        from ..config import load_yaml
        path = WORK_ROOT / "config" / "experiments" / f"{experiment_name}.yaml"
        if not path.exists():
            raise ValueError(f"Unknown experiment: {experiment_name}")
        experiment = load_yaml(path)
        cameras = copy.deepcopy(self.workspace.cameras)
        if not cameras:
            raise ValueError("No cameras uploaded. Add videos first.")
        name = experiment.get("name", experiment_name)
        state = {"name": name, "status": "queued" if self.busy() else "running",
                 "done": 0, "total": 0, "error": None}
        with self.lock:
            self.comparisons[name] = state

        def progress(done, total):
            with self.lock:
                state["done"] = done
                state["total"] = total

        def worker():
            self._acquire_lane()
            try:
                with self.lock:
                    state["status"] = "running"
                self.workspace.release_models()
                compare_module.run_comparison(experiment, cameras, progress=progress)
                with self.lock:
                    state["status"] = "done"
            except Exception as error:
                with self.lock:
                    state["status"] = "error"
                    state["error"] = str(error)
            finally:
                self._release_lane()

        threading.Thread(target=worker, daemon=True).start()
        return state

    def start_model_compare(self, vary_key, options, base=None, ground_truth=None):
        """Wizard-driven comparison: same footage, one component varied."""
        import sys
        import time as _time
        sys.path.insert(0, str(PROJECT_ROOT))
        import compare as compare_module
        cameras = copy.deepcopy(self.workspace.cameras)
        if not cameras:
            raise ValueError("No cameras uploaded. Add videos first.")
        if not options or len(options) < 2:
            raise ValueError("Pick at least two options to compare.")
        name = f"compare_{vary_key}_{_time.strftime('%H%M%S')}"
        experiment = {"name": name, "base": base or {}, "vary": {vary_key: options}, "repeats": 1}
        if ground_truth:
            experiment["ground_truth"] = ground_truth
        state = {"name": name, "status": "queued" if self.busy() else "running",
                 "done": 0, "total": len(options), "error": None}
        with self.lock:
            self.comparisons[name] = state

        def progress(done, total):
            with self.lock:
                state["done"] = done
                state["total"] = total

        def worker():
            self._acquire_lane()
            try:
                with self.lock:
                    state["status"] = "running"
                self.workspace.release_models()
                compare_module.run_comparison(experiment, cameras, progress=progress)
                with self.lock:
                    state["status"] = "done"
            except Exception as error:
                with self.lock:
                    state["status"] = "error"
                    state["error"] = str(error)
            finally:
                self._release_lane()

        threading.Thread(target=worker, daemon=True).start()
        return state

    def get_comparison(self, name):
        """Live comparison status, or results read from disk when finished."""
        with self.lock:
            if name in self.comparisons:
                state = dict(self.comparisons[name])
                if state["status"] in ("running", "queued"):
                    return state
        folder = PROJECT_ROOT / "comparisons" / name
        results = []
        results_path = folder / "results.csv"
        if results_path.exists():
            import csv as csv_module
            with open(results_path, newline="", encoding="utf-8") as handle:
                results = list(csv_module.DictReader(handle))
        summary_md = (folder / "summary.md").read_text(encoding="utf-8") if (folder / "summary.md").exists() else ""
        with self.lock:
            error = self.comparisons.get(name, {}).get("error")
        return {"name": name, "status": "done" if results else "unknown",
                "results": results, "summary_md": summary_md, "error": error}

    def list_comparisons(self):
        """Names of comparisons present on disk or running."""
        names = set()
        folder = PROJECT_ROOT / "comparisons"
        if folder.exists():
            names.update(p.name for p in folder.iterdir() if p.is_dir())
        with self.lock:
            names.update(self.comparisons)
        return sorted(names)
