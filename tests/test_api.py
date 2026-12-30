"""The web service: login, access, streaming, the queue and rate limits."""

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from rag.api.app import create_app
from rag.api.users import add_user
from rag.query.answer import Answer, Citation
from rag.query.search import Hit
from rag.trace import explain, feedback_file, feedback_for, read_traces


class Ask:
    """Stands in for the pipeline and remembers who it was asked for."""

    def __init__(self):
        self.calls, self.running, self.most = [], 0, 0

    def __call__(self, question, *, tenant, groups, on_token, trace):
        self.calls.append((question, tenant, groups))
        self.running += 1
        self.most = max(self.most, self.running)
        time.sleep(0.05)
        self.running -= 1
        if question == "boom":
            raise RuntimeError("secret internal detail")
        on_token("Friday ")
        on_token("[S1].")
        trace["outcome"] = "answered"
        hit = Hit("c1", "s/a.md", "Salaries are paid on Friday.", ["Pay"], 3, 4.0, header="Pay")
        return Answer(True, "Friday [S1].", [Citation("S1", "c1", "s/a.md", 3, ["Pay"])], context=[hit])


@pytest.fixture
def service(tmp_path):
    users = tmp_path / "users.toml"
    add_user(users, "ann", "correct horse", tenant="default", groups=["all", "hr"])
    add_user(users, "bob", "battery staple", tenant="default", groups=["all"])
    ask = Ask()
    app = create_app(ask, users, tmp_path / "traces", {"llm": "m"}, per_minute=5, max_waiting=3)
    return TestClient(app), ask, users, tmp_path / "traces"


def token(client, name="ann", password="correct horse"):
    response = client.post("/login", json={"username": name, "password": password})
    return {"Authorization": f"Bearer {response.json()['token']}"}


def events(response):
    blocks = [b.split("\n", 1) for b in response.text.strip().split("\n\n")]
    return [(name.removeprefix("event: "), json.loads(data.removeprefix("data: "))) for name, data in blocks]


def test_groups_come_from_the_login_and_never_from_the_request(service):
    client, ask, _, _ = service
    bob = token(client, "bob", "battery staple")
    for extra in ({"groups": ["hr"]}, {"tenant": "other"}):
        assert client.post("/ask", json={"question": "q", **extra}, headers=bob).status_code == 422
    assert client.post("/ask?groups=hr", json={"question": "q"}, headers=bob).status_code == 200
    assert ask.calls == [("q", "default", ["all"])]


def test_nothing_works_without_a_valid_login(service):
    client, ask, users, _ = service
    assert client.post("/ask", json={"question": "q"}).status_code == 401
    assert (
        client.post("/ask", json={"question": "q"}, headers={"Authorization": "Bearer x"}).status_code == 401
    )
    assert client.post("/login", json={"username": "ann", "password": "wrong"}).status_code == 401
    assert client.post("/login", json={"username": "eve", "password": "wrong"}).status_code == 401
    ann = token(client)
    users.write_text("", encoding="utf-8")  # the account is removed
    assert client.post("/ask", json={"question": "q"}, headers=ann).status_code == 401
    assert ask.calls == []
    assert "correct horse" not in users.read_text(encoding="utf-8")


def test_password_guessing_is_slowed(service):
    client = service[0]
    codes = [client.post("/login", json={"username": "ann", "password": "no"}).status_code for _ in range(7)]
    assert codes == [401] * 5 + [429] * 2
    assert client.post("/login", json={"username": "ann", "password": "correct horse"}).status_code == 429


def test_the_answer_is_streamed_then_given_in_full_and_traced(service):
    client, _, _, traces = service
    seen = events(client.post("/ask", json={"question": "pay day?"}, headers=token(client)))
    assert [name for name, _ in seen] == ["queued", "token", "token", "done"]
    done = seen[-1][1]
    assert (done["answer"], done["citations"][0]["doc_id"]) == ("Friday [S1].", "s/a.md")
    (record,) = read_traces(traces)
    assert record["trace_id"] == done["trace_id"]
    assert (record["user"], record["question"], record["outcome"]) == ("ann", "pay day?", "answered")


def test_a_failure_is_traced_but_not_described_to_the_caller(service):
    client, _, _, traces = service
    response = client.post("/ask", json={"question": "boom"}, headers=token(client))
    assert events(response)[-1][0] == "error" and "secret" not in response.text
    assert "secret internal detail" in read_traces(traces)[0]["error"]


def test_questions_are_answered_one_at_a_time_and_the_queue_is_limited(service):
    client, ask, _, _ = service
    ann, codes = token(client), []
    threads = [
        threading.Thread(
            target=lambda: codes.append(client.post("/ask", json={"question": "q"}, headers=ann).status_code)
        )
        for _ in range(5)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert ask.most == 1
    assert sorted(codes).count(503) >= 1 and codes.count(200) >= 3


def test_each_user_has_a_rate_limit(service):
    client = service[0]
    ann, bob = token(client), token(client, "bob", "battery staple")
    codes = [client.post("/ask", json={"question": "q"}, headers=ann).status_code for _ in range(7)]
    assert codes == [200] * 5 + [429] * 2
    assert client.post("/ask", json={"question": "q"}, headers=bob).status_code == 200


def ask_once(client, headers):
    return events(client.post("/ask", json={"question": "pay day?"}, headers=headers))[-1][1]


def test_a_citation_comes_with_the_passage_it_points_to(service):
    client = service[0]
    (citation,) = ask_once(client, token(client))["citations"]
    assert citation["text"] == "Salaries are paid on Friday."


def test_feedback_is_linked_to_its_trace(service):
    client, _, _, traces = service
    ann = token(client)
    trace_id = ask_once(client, ann)["trace_id"]
    for rating, comment in (("up", ""), ("down", "out of date")):
        body = {"trace_id": trace_id, "rating": rating, "comment": comment}
        assert client.post("/feedback", json=body, headers=ann).status_code == 200
    (record,) = read_traces(traces)
    latest = feedback_for(feedback_file(traces), record["trace_id"])
    assert (latest["rating"], latest["comment"], latest["user"]) == ("down", "out of date", "ann")
    assert "Feedback: down (out of date)" in explain(record, latest)


def test_only_the_person_who_asked_can_rate_an_answer(service):
    client, _, _, traces = service
    trace_id = ask_once(client, token(client))["trace_id"]
    bob = token(client, "bob", "battery staple")
    for wanted in (trace_id, "0" * 16):
        response = client.post("/feedback", json={"trace_id": wanted, "rating": "up"}, headers=bob)
        assert response.status_code == 404
    assert client.post("/feedback", json={"trace_id": trace_id, "rating": "up"}).status_code == 401
    assert not feedback_file(traces).exists()


def test_who_am_i_and_signing_out(service):
    client = service[0]
    ann = token(client)
    assert client.get("/me", headers=ann).json() == {"username": "ann", "groups": ["all", "hr"]}
    assert client.post("/logout", headers=ann).status_code == 200
    assert client.get("/me", headers=ann).status_code == 401


def test_the_page_runs_only_its_own_code_and_never_reads_text_as_html(service):
    client = service[0]
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "default-src 'self'" in page.headers["content-security-policy"]
    script = client.get("/static/app.js").text
    assert client.get("/static/app.css").status_code == 200
    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert unsafe not in script
    assert "http://" not in page.text and "https://" not in page.text  # nothing is fetched from outside
    assert client.get("/static/..%2Fapp.py").status_code == 404
