"""Drives automated personas (Playwright) against the FeedProbe site and saves the raw logs."""
import asyncio, itertools, json, subprocess, sys, time, urllib.request
import numpy as np
from playwright.async_api import async_playwright

BASE = "http://127.0.0.1:8765"
STEPS, REPS, CONC = 25, 2, 8
import os
RECS = os.environ.get("RECS", "random,content,lsa_fast,content_mmr").split(",")
OUT = os.environ.get("OUT", "logs.json")
RESET_AT = int(os.environ.get("RESET_AT", "0"))
INTERESTS = ["World", "Sports", "Business", "SciTech"]
BEHAV = {"focused": (0.85, 0.02), "curious": (0.60, 0.20), "random_clicker": (0.30, 0.30)}  # (p on-interest, p other)
DWELL = {"deep": 40.0, "glance": 16.0}
MAX_CLICKS = 3


async def persona(browser, sem, meta, post):
    async with sem:
        sid, rec, interest, beh, dw, seed = meta
        rng = np.random.default_rng(seed + 999)
        await post(f"/start?sid={sid}&rec={rec}&seed={seed}")
        page = await browser.new_page()
        async def add_dwell(route):                  # persona's reading time is sent with the read request
            await route.continue_(url=route.request.url + f"&dwell={DWELL[dw]}")
        await page.route("**/read/**", add_dwell)
        await page.goto(f"{BASE}/feed?sid={sid}")
        for step in range(STEPS):
            items = await page.eval_on_selector_all("article", "e=>e.map(x=>[x.dataset.id,x.dataset.cat])")
            p_on, p_off = BEHAV[beh]
            todo = [a for a, c in items if rng.random() < (p_on if c == interest else p_off)][:MAX_CLICKS]
            for a in todo:
                await page.click(f'a.read[data-id="{a}"]')
                await page.wait_for_selector("#back")
                await page.click("#back")            # cached feed of this step (no new impressions)
                await page.wait_for_selector("article")
            if RESET_AT and step + 1 == RESET_AT:
                await post(f"/reset?sid={sid}")
            if step < STEPS - 1:
                await page.click("#next"); await page.wait_for_selector("article")
        await page.close()


async def main():
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--port", "8765", "--log-level", "warning"])
    for _ in range(120):
        try: urllib.request.urlopen(BASE + "/export"); break
        except Exception: time.sleep(1)
    def post_sync(path): urllib.request.urlopen(urllib.request.Request(BASE + path, method="POST"))
    async def post(path): await asyncio.to_thread(post_sync, path)
    metas = []
    for i, (rec, it, beh, dw, r) in enumerate(itertools.product(RECS, INTERESTS, BEHAV, DWELL, range(REPS))):
        metas.append((f"{RECS[0][:3]}{i:04d}", rec, it, beh, dw, i))
    t = time.time()
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        sem = asyncio.Semaphore(CONC)
        await asyncio.gather(*[persona(browser, sem, m, post) for m in metas])
        await browser.close()
    data = json.load(urllib.request.urlopen(BASE + "/export"))
    data["sessions"] = [dict(sid=m[0], rec=m[1], interest=m[2], behavior=m[3], dwell=m[4]) for m in metas]
    json.dump(data, open(OUT, "w"))
    print("sessions", len(metas), "impressions", len(data["impressions"]), "clicks", len(data["clicks"]), f"{time.time()-t:.0f}s")
    srv.terminate()

asyncio.run(main())
