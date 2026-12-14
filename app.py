import io
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

import auth
import engine

app = FastAPI(title="Price Surface Engine", docs_url=None, redoc_url=None, openapi_url=None)
MAX_BYTES = 20_000_000


class Credentials(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)


@app.middleware("http")
async def require_login(request: Request, call_next):
    path = request.url.path
    if path not in ("/login", "/api/login") and not auth.valid(request.cookies.get("session")):
        if path.startswith("/api/"):
            return JSONResponse({"detail": "Please sign in."}, 401)
        return RedirectResponse("/login", 303)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/login")
def login_page():
    return FileResponse(Path(__file__).parent / "static" / "login.html")


@app.post("/api/login")
def sign_in(c: Credentials, request: Request):
    if auth.locked(c.email.strip().lower()):
        raise HTTPException(429, "Too many attempts. Try again in 15 minutes.")
    token = auth.login(c.email, c.password)
    if not token:
        raise HTTPException(401, "Email or password is incorrect.")
    https = "https" in (request.url.scheme, request.headers.get("x-forwarded-proto"))
    response = JSONResponse({"ok": True})
    response.set_cookie("session", token, max_age=auth.SESSION_SECONDS,
                        httponly=True, samesite="lax", secure=https)
    return response


@app.post("/api/logout")
def sign_out(request: Request):
    auth.logout(request.cookies.get("session"))
    response = JSONResponse({"ok": True})
    response.delete_cookie("session")
    return response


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
