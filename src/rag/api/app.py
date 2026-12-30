"""The service: log in, ask, and get the answer as it is written.

Run: uv run python -m rag.api.app        (this machine only, port 8000)

POST /login {"username", "password"} gives a token. POST /ask {"question"} with that token answers as
server-sent events: queued, token, then done or error. The done event holds the checked answer and
replaces the streamed text.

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

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from rag.api.users import PATH, check, load_users
from rag.trace import FOLDER, write_trace

TOKEN_SECONDS = 8 * 3600
FAILED_LOGINS_PER_MINUTE = 5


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
                events.put(event("done", {
                    "trace_id": trace["trace_id"], "found": result.found, "answer": result.text,
                    "citations": [asdict(c) for c in result.citations],
                }))  # fmt: skip
            except Exception as error:
                trace["outcome"], trace["error"] = "error", f"{type(error).__name__}: {error}"
                message = "The answer could not be produced"
                events.put(event("error", {"trace_id": trace["trace_id"], "message": message}))
            finally:
                with counter:
                    waiting[0] -= 1
                try:
                    write_trace(traces, trace)
                finally:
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
