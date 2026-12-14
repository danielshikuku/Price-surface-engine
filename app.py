import io
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from starlette.concurrency import run_in_threadpool

import engine

app = FastAPI(title="Price Surface Engine")
MAX_BYTES = 20_000_000


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@lru_cache(maxsize=1)
def demo_result():
    return engine.analyse(engine.demo_data())


@app.get("/api/demo")
def demo():
    return demo_result()


@app.get("/api/sample.csv", response_class=PlainTextResponse)
def sample():
    return engine.demo_data().drop(columns="true_elasticity").to_csv(index=False)


@app.post("/api/analyse")
async def analyse(request: Request):
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(413, "File is larger than 20 MB.")
    try:
        df = pd.read_csv(io.BytesIO(bytes(body)))
        return await run_in_threadpool(engine.analyse, df)
    except ValueError as err:
        raise HTTPException(422, str(err))
