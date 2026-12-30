"""The service: log in, ask, and get the answer as it is written.

Run: uv run python -m rag.api.app        (this machine only, port 8000)

GET / is the web page. POST /login {"username", "password"} gives a token. POST /ask {"question"} with
that token answers as server-sent events: queued, token, then done or error. The done event holds the
checked answer and replaces the streamed text. POST /feedback rates an answer; only the person who
asked may.

Tenant and groups come from the account, read again on every request. Nothing in a request can set them.
"""

import json
import queue
import secrets
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from rag.api.users import PATH, check, load_users
from rag.trace import FOLDER, feedback_file, read_traces, write_feedback, write_trace

TOKEN_SECONDS = 8 * 3600
FAILED_LOGINS_PER_MINUTE = 5
WEB = Path(__file__).parent / "web"
FILES = {"app.js": "text/javascript", "app.css": "text/css", "icon.svg": "image/svg+xml"}
# Only this server's own files may run or load, and no other site may frame the page.
HEADERS = {
    "Content-Security-Policy": "default-src 'self'; base-uri 'none'; form-action 'self'; "
    "frame-ancestors 'none'; object-src 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a request that tries to name its own groups is refused
    question: str = Field(min_length=1, max_length=2000)


class Window:
    """How many times each name did something in the last minute."""

    def __init__(self, limit: int, clock: Callable[[], float] = time.monotonic):
        self.limit, self.clock, self.times = limit, clock, defaultdict(deque)
        self.lock = threading.Lock()

    def full(self, name: str) -> bool:
        with self.lock:
            times, now = self.times[name], self.clock()
            while times and times[0] <= now - 60:
                times.popleft()
            return len(times) >= self.limit

    def add(self, name: str) -> None:
        with self.lock:
            self.times[name].append(self.clock())


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trace_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=1000)


def cited(result) -> list[dict]:
    """Each citation with the passage it points to, which the caller was allowed to search."""
    text = {hit.chunk_id: hit.text for hit in result.context}
    return [asdict(c) | {"text": text.get(c.chunk_id, "")} for c in result.citations]


def event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    ask: Callable,
    users_path: Path,
    traces: Path,
    versions: dict,
    *,
    per_minute: int = 10,
    max_waiting: int = 5,
) -> FastAPI:
    app = FastAPI(title="Document search", docs_url=None, redoc_url=None, openapi_url=None)
    tokens: dict[str, tuple[str, float]] = {}
    logins, questions = Window(FAILED_LOGINS_PER_MINUTE), Window(per_minute)
    gpu, waiting, counter = threading.Lock(), [0], threading.Lock()

    def account(authorization: str = Header(default="")) -> tuple[str, dict]:
        name, expires = tokens.get(authorization.removeprefix("Bearer "), ("", 0))
        user = load_users(users_path).get(name)
        if user is None or expires < time.monotonic():
            raise HTTPException(401, "Log in first")
        return name, user

    @app.middleware("http")
    async def guarded(request, call_next):
        response = await call_next(request)
        response.headers.update(HEADERS)
        return response

    @app.get("/")
    def page():
        return FileResponse(WEB / "index.html", media_type="text/html")

    @app.get("/static/{name}")
    def static(name: str):
        if name not in FILES:
            raise HTTPException(404, "No such file")
        return FileResponse(WEB / name, media_type=FILES[name])

    @app.get("/me")
    def me(who: tuple[str, dict] = Depends(account)):
        return {"username": who[0], "groups": who[1]["groups"]}

    @app.post("/logout")
    def logout(authorization: str = Header(default="")):
        tokens.pop(authorization.removeprefix("Bearer "), None)
        return {}

    @app.post("/feedback")
    def rate(body: Feedback, who: tuple[str, dict] = Depends(account)):
        asked = any(r["trace_id"] == body.trace_id and r.get("user") == who[0] for r in read_traces(traces))
        if not asked:
            raise HTTPException(404, "No such answer")
        record = {"time": datetime.now().isoformat(timespec="seconds"), "user": who[0]} | body.model_dump()
        write_feedback(feedback_file(traces), record)
        return {}

    @app.post("/login")
    def login(body: Login):
        if logins.full(body.username):
            raise HTTPException(429, "Too many failed attempts; wait a minute")
        if not check(load_users(users_path), body.username, body.password):
            logins.add(body.username)
            raise HTTPException(401, "Wrong name or password")
        token = secrets.token_urlsafe(32)
        tokens[token] = (body.username, time.monotonic() + TOKEN_SECONDS)
        return {"token": token}

    @app.post("/ask")
    def answer(body: Question, who: tuple[str, dict] = Depends(account)):
        name, user = who
        if questions.full(name):
            raise HTTPException(429, "Too many questions; wait a minute")
        with counter:
            # One is being answered; the rest wait behind it.
            if waiting[0] > max_waiting:
                raise HTTPException(503, "Busy; try again shortly")
            position = waiting[0]
            waiting[0] += 1
        questions.add(name)
        events: queue.Queue = queue.Queue()
        trace = {
            "trace_id": secrets.token_hex(8),
            "time": datetime.now().isoformat(timespec="seconds"),
            "user": name,
            "question": body.question,
            "versions": versions,
        }

        def work() -> None:
            # Runs to the end even if the caller goes away, so the queue and the trace stay right.
            start = time.perf_counter()
            last = None
            try:
                with gpu:
                    trace["queued_ms"] = round((time.perf_counter() - start) * 1000)
                    result = ask(
                        body.question,
                        tenant=user["tenant"],
                        groups=list(user["groups"]),
                        on_token=lambda text: events.put(event("token", {"text": text})),
                        trace=trace,
                    )
                last = event("done", {
                    "trace_id": trace["trace_id"], "found": result.found, "answer": result.text,
                    "citations": cited(result),
                })  # fmt: skip
            except Exception as error:
                trace["outcome"], trace["error"] = "error", f"{type(error).__name__}: {error}"
                message = "The answer could not be produced"
                last = event("error", {"trace_id": trace["trace_id"], "message": message})
            finally:
                with counter:
                    waiting[0] -= 1
                try:
                    write_trace(traces, trace)
                finally:
                    events.put(last)
                    events.put(None)

        threading.Thread(target=work, daemon=True).start()

        def stream():
            yield event("queued", {"ahead": position})
            while (item := events.get()) is not None:
                yield item

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main() -> None:
    import uvicorn

    from rag.query.ask import pipeline

    if not load_users(PATH):
        raise SystemExit("No accounts yet. Add one with: uv run python -m rag.api.users <name>")
    ask, setup = pipeline()
    # Plain HTTP, so this machine only. Put a TLS proxy in front before anyone else connects.
    uvicorn.run(create_app(ask, PATH, FOLDER, setup), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
