"""Routes for the "Label people" page (building our own Re-ID dataset)."""

from pathlib import Path

from fastapi import Body, HTTPException
from fastapi.responses import FileResponse

from ..labeling import DATASETS, cached_dataset, get_dataset, list_datasets
from ..registry import get_model, load_registry


def register(app, workspace):
    def dataset(name):
        # Fast path: every question and picture asks for the dataset; reading the
        # settings and the model registry each time cost ~0.5 s per request.
        ready = cached_dataset(name)
        if ready is not None:
            return ready
        config = workspace.effective_config()
        reid_name = workspace.reid_name(config)
        entry = get_model(load_registry(), reid_name, "reid", "person") if reid_name else None
        try:
            return get_dataset(name, embedder=workspace.get_reid(config), model_name=reid_name or "none",
                               thresholds=(entry or {}).get("thresholds"))
        except FileNotFoundError as error:
            raise HTTPException(404, str(error))

    def guard(call):
        try:
            return call()
        except KeyError:
            raise HTTPException(404, "Unknown window")
        except ValueError as error:
            raise HTTPException(400, str(error))

    @app.get("/api/label/datasets")
    def label_datasets():
        return [{"name": n, "stats": dataset(n).stats()} for n in list_datasets()]

    @app.get("/api/label/{name}/windows")
    def label_windows(name: str):
        ds = dataset(name)
        return {"windows": ds.windows(), "stats": ds.stats(), "cameras": ds.cameras,
                "thresholds": {"strict": ds.strict, "possible": ds.possible}}

    @app.get("/api/label/{name}/window/{window}")
    def label_window(name: str, window: str):
        ds = dataset(name)
        return guard(lambda: ds.window_view(window))

    @app.post("/api/label/{name}/window/{window}/merge")
    def label_merge(name: str, window: str, body: dict = Body(...)):
        ds = dataset(name)
        person = guard(lambda: ds.merge(window, body.get("persons"), body.get("tracklets"), bool(body.get("force"))))
        return {"person": person}

    @app.post("/api/label/{name}/window/{window}/split")
    def label_split(name: str, window: str, body: dict = Body(...)):
        ds = dataset(name)
        return {"person": guard(lambda: ds.split(window, body.get("tracklets") or []))}

    @app.post("/api/label/{name}/window/{window}/junk")
    def label_junk(name: str, window: str, body: dict = Body(...)):
        ds = dataset(name)
        guard(lambda: ds.junk(window, body.get("tracklets") or []))
        return {"ok": True}

    @app.post("/api/label/{name}/window/{window}/status")
    def label_status(name: str, window: str, body: dict = Body(...)):
        ds = dataset(name)
        guard(lambda: ds.set_status(window, body.get("status")))
        return ds.stats()

    @app.get("/api/label/{name}/next-window")
    def label_next_window(name: str):
        ds = dataset(name)
        return {"window": ds.next_window(), "stats": ds.stats(), "windows": ds.windows()}

    @app.get("/api/label/{name}/window/{window}/question")
    def label_question(name: str, window: str):
        ds = dataset(name)
        return guard(lambda: ds.next_question(window))

    @app.post("/api/label/{name}/window/{window}/answer")
    def label_answer(name: str, window: str, body: dict = Body(...)):
        ds = dataset(name)
        guard(lambda: ds.answer(window, body.get("id", ""), body.get("answer")))
        return guard(lambda: ds.next_question(window))

    @app.post("/api/label/{name}/window/{window}/undo")
    def label_undo(name: str, window: str):
        ds = dataset(name)
        guard(lambda: ds.undo(window))
        return guard(lambda: ds.next_question(window))

    @app.get("/api/label/{name}/joins/next")
    def label_join_next(name: str):
        return dataset(name).next_join_review()

    @app.post("/api/label/{name}/joins/answer")
    def label_join_answer(name: str, body: dict = Body(...)):
        ds = dataset(name)
        guard(lambda: ds.review_join(body.get("window"), body.get("index"), body.get("answer")))
        return ds.next_join_review()

    @app.get("/api/label/{name}/lookalikes/next")
    def label_lookalike_next(name: str):
        return dataset(name).next_lookalike()

    @app.post("/api/label/{name}/lookalikes/answer")
    def label_lookalike_answer(name: str, body: dict = Body(...)):
        ds = dataset(name)
        verdict = "same" if body.get("answer") == "same" else "different"  # can't tell keeps them apart
        guard(lambda: ds.decide_pair(body.get("a"), body.get("b"), verdict))
        return ds.next_lookalike()

    @app.get("/api/label/{name}/lookalikes")
    def label_lookalikes(name: str):
        return dataset(name).lookalikes()

    @app.post("/api/label/{name}/pair")
    def label_pair(name: str, body: dict = Body(...)):
        ds = dataset(name)
        guard(lambda: ds.decide_pair(body.get("a"), body.get("b"), body.get("verdict")))
        return ds.stats()

    @app.post("/api/label/{name}/export")
    def label_export(name: str):
        return dataset(name).export()

    @app.get("/api/label/{name}/image")
    def label_image(name: str, path: str):
        root = (DATASETS / name).resolve()
        file = (root / path).resolve()
        if root not in file.parents or file.suffix.lower() != ".jpg" or not file.exists():
            raise HTTPException(404, "No such picture")
        return FileResponse(file, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})
