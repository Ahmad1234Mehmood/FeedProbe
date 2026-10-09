"""FeedProbe: a tiny news-feed website. The recommender behind it is a black box for the personas."""
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from recommenders import load_corpus, Engine

df = load_corpus()
engine = Engine(df)
app = FastAPI()
S = {}            # sid -> dict(rec, state, rng, step, feeds)
IMPR, CLICKS = [], []


@app.post("/start")
async def start(sid: str, rec: str, seed: int = 0):
    S[sid] = dict(rec=rec, st=engine.new_state(), rng=np.random.default_rng(seed), step=0, feeds={})
    return {"ok": 1}


@app.post("/reset")
async def reset(sid: str):
    S[sid]["st"] = engine.new_state()
    return {"ok": 1}


@app.get("/feed")
async def feed(sid: str, step: int | None = None):
    s = S[sid]
    if step is None:                                   # new page -> new feed, redirect to cached URL
        s["step"] += 1
        ids = engine.recommend(s["rec"], s["st"], s["rng"])
        s["feeds"][s["step"]] = ids
        for pos, a in enumerate(ids):
            IMPR.append((sid, s["step"], pos, a, engine.cats[a]))
        return RedirectResponse(f"/feed?sid={sid}&step={s['step']}", status_code=302)
    ids = s["feeds"][step]
    items = "".join(
        f'<article data-id="{a}" data-cat="{engine.cats[a]}"><h3>{df.title[a]}</h3>'
        f'<a class="read" data-id="{a}" href="/read/{a}?sid={sid}&step={step}">read</a></article>' for a in ids)
    return HTMLResponse(f'<html><body><h1>FeedProbe</h1>{items}<a id="next" href="/feed?sid={sid}">next</a></body></html>')


@app.get("/read/{aid}")
async def read(aid: int, sid: str, step: int, dwell: float = 40.0):
    s = S[sid]
    w = min(dwell / 40.0, 1.0)
    engine.update(s["st"], aid, w)
    CLICKS.append((sid, step, aid, engine.cats[aid], dwell))
    return HTMLResponse(f'<html><body><p>{df.text[aid]}</p><a id="back" href="/feed?sid={sid}&step={step}">back</a></body></html>')


@app.get("/export")
async def export():
    return JSONResponse({"impressions": IMPR, "clicks": CLICKS})
