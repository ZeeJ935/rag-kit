"use strict";

// Document text and model output only ever become text nodes, never markup or links.

const $ = (id) => document.getElementById(id);
let token = sessionStorage.getItem("token");
let busy = false;
let opener = null;

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c !== null));
  return node;
}

async function call(path, body) {
  const headers = token ? { Authorization: `Bearer ${token}` } : {};
  if (body) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    const error = new Error(typeof detail === "string" ? detail : "The request was not accepted");
    error.status = response.status;
    throw error;
  }
  return response;
}

/* Sign in and out */

function showSignIn(message = "") {
  token = null;
  sessionStorage.removeItem("token");
  $("app").hidden = true;
  $("signin").hidden = false;
  $("signin-error").textContent = message;
  // Nothing of one person's session may stay for the next.
  $("thread").replaceChildren();
  $("history").replaceChildren();
  $("welcome").hidden = false;
  closeSource();
  $("username").focus();
}

async function showApp() {
  const me = await (await call("/me")).json();
  $("who-name").textContent = me.username;
  $("who-groups").textContent = `Access: ${me.groups.join(", ")}`;
  $("who-groups").title = me.groups.join(", ");
  $("avatar").textContent = me.username.slice(0, 1);
  $("signin").hidden = true;
  $("app").hidden = false;
  $("question").focus();
}

$("signin-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    const body = { username: $("username").value, password: $("password").value };
    token = (await (await call("/login", body)).json()).token;
    sessionStorage.setItem("token", token);
    $("password").value = "";
    await showApp();
  } catch (error) {
    showSignIn(error.message);
  }
});

$("signout").addEventListener("click", async () => {
  await call("/logout", {}).catch(() => {});
  showSignIn();
});

/* The answer text: paragraphs, lists, headings, bold, code and citation numbers. */

function inline(text, citations) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\[S\d+\])/);
  return parts.filter(Boolean).map((part) => {
    if (part.startsWith("**") && part.endsWith("**")) return el("strong", {}, part.slice(2, -2));
    if (part.startsWith("`") && part.endsWith("`")) return el("code", {}, part.slice(1, -1));
    const id = /^\[(S\d+)\]$/.exec(part)?.[1];
    if (!id) return document.createTextNode(part);
    const citation = citations.get(id);
    if (!citation) return document.createTextNode(part);
    return el("button", {
      type: "button",
      className: "cite",
      "aria-label": `Source ${citation.number}: ${title(citation)}`,
      onclick: (event) => openSource(citation, event.currentTarget),
    }, String(citation.number));
  });
}

function render(text, citations) {
  const blocks = [];
  let list = null;
  for (const line of text.split("\n")) {
    const item = /^\s*(?:[-*•]|(\d+)[.)])\s+(.*)$/.exec(line);
    const heading = /^#{1,6}\s+(.*)$/.exec(line);
    if (item) {
      const tag = item[1] ? "ol" : "ul";
      if (list?.tagName.toLowerCase() !== tag) {
        list = el(tag, item[1] ? { start: Number(item[1]) } : {});
        blocks.push(list);
      }
      list.append(el("li", {}, ...inline(item[2], citations)));
      continue;
    }
    list = null;
    if (heading) blocks.push(el("h3", {}, ...inline(heading[1], citations)));
    else if (line.trim()) blocks.push(el("p", {}, ...inline(line, citations)));
  }
  return blocks;
}

/* Sources */

const title = (citation) =>
  citation.section_path[0] || citation.doc_id.split("/").pop().replace(/\.\w+$/, "");

function where(citation) {
  const parts = citation.section_path.slice(1);
  if (citation.page) parts.push(`page ${citation.page}`);
  return parts.join(" › ");
}

function openSource(citation, from) {
  opener = from;
  $("source-title").textContent = `${citation.number}. ${title(citation)}`;
  $("source-path").textContent = citation.doc_id;
  $("source-where").textContent = where(citation);
  $("source-text").textContent = citation.text;
  $("source").hidden = false;
  $("source-close").focus();
}

function closeSource() {
  if ($("source").hidden) return;
  $("source").hidden = true;
  if (opener?.isConnected) opener.focus();
}

$("source-close").addEventListener("click", closeSource);
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  closeSource();
  toggleMenu(false);
});

function sourceList(citations) {
  const cards = [...citations.values()].map((citation) =>
    el("button", {
      type: "button",
      className: "card",
      onclick: (event) => openSource(citation, event.currentTarget),
    },
      el("b", {}, String(citation.number)),
      el("strong", {}, title(citation)),
      el("small", {}, where(citation) || citation.doc_id),
    ));
  return el("div", { className: "sources" }, el("h3", {}, "Sources"), el("div", { className: "cards" }, ...cards));
}

/* Feedback */

function feedbackBar(traceId) {
  const note = el("span", { className: "muted", role: "status" });
  const input = el("input", { maxLength: 1000, placeholder: "What was wrong? (optional)", "aria-label": "Comment" });
  const form = el("form", { className: "comment", hidden: true },
    input, el("button", { className: "button", type: "submit" }, "Send"));
  let rating = null;

  async function send(comment = "") {
    try {
      await call("/feedback", { trace_id: traceId, rating, comment });
      note.textContent = "Thanks, saved.";
      return true;
    } catch (error) {
      if (error.status === 401) showSignIn("Sign in again");
      note.textContent = error.message;
      return false;
    }
  }

  const buttons = [["up", "👍 Helpful"], ["down", "👎 Not helpful"]].map(([value, label]) =>
    el("button", {
      type: "button",
      className: "rate",
      "aria-pressed": "false",
      onclick: async () => {
        rating = value;
        if (!(await send())) return;
        for (const b of buttons) b.setAttribute("aria-pressed", String(b === buttons[value === "up" ? 0 : 1]));
        form.hidden = value !== "down";
        if (value === "down") input.focus();
      },
    }, label));

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (await send(input.value.trim())) form.hidden = true;
  });

  const ref = el("button", {
    type: "button",
    className: "link ref",
    title: "Copy the reference used to look this answer up",
    onclick: async () => {
      await navigator.clipboard.writeText(traceId);
      note.textContent = "Reference copied.";
    },
  }, `Ref ${traceId}`);

  return el("div", { className: "actions" }, ...buttons, note, ref, form);
}

/* Asking */

async function* events(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const [name, data] = buffer.slice(0, end).split("\n");
      buffer = buffer.slice(end + 2);
      yield [name.slice("event: ".length), JSON.parse(data.slice("data: ".length))];
    }
  }
}

function setBusy(value) {
  busy = value;
  $("send").disabled = value;
  $("send").textContent = value ? "Working…" : "Ask";
}

function follow() {
  const box = $("scroller");
  // Only keep up with the answer if the reader has not scrolled away.
  if (box.scrollHeight - box.scrollTop - box.clientHeight < 140) box.scrollTop = box.scrollHeight;
}

async function ask(question) {
  setBusy(true);
  $("welcome").hidden = true;
  const status = el("span", {}, "Searching your documents…");
  const body = el("div", { className: "body" }, el("div", { className: "status" }, el("span", { className: "spinner" }), status));
  const card = el("article", { className: "answer" }, body);
  const turn = el("section", { className: "turn" }, el("p", { className: "question" }, question), card);
  $("thread").append(turn);
  $("history").prepend(el("button", {
    type: "button",
    title: question,
    onclick: () => {
      turn.scrollIntoView({ behavior: "smooth" });
      toggleMenu(false);
    },
  }, question));
  turn.scrollIntoView();

  let written = "";
  let finished = false;
  const fail = (message) => {
    card.classList.add("failed");
    body.replaceChildren(el("p", {}, message), el("button", {
      type: "button",
      className: "button",
      onclick: () => !busy && ask(question),
    }, "Try again"));
  };

  try {
    for await (const [name, data] of events(await call("/ask", { question }))) {
      if (name === "queued" && data.ahead) status.textContent = `Waiting: ${data.ahead} ahead of you…`;
      if (name === "token") {
        written += data.text;
        body.replaceChildren(...render(written, new Map()));
        follow();
      }
      if (name === "done") {
        finished = true;
        const citations = new Map(data.citations.map((c, i) => [c.id, { ...c, number: i + 1 }]));
        if (data.found) {
          body.replaceChildren(...render(data.answer, citations));
          if (citations.size) card.append(sourceList(citations));
        } else {
          card.classList.add("missing");
          body.replaceChildren(
            el("p", {}, el("strong", {}, "Not found in your documents.")),
            el("p", {}, "Try naming the policy, team or product, or use the words the document would use."),
          );
        }
        turn.append(feedbackBar(data.trace_id));
        follow();
      }
      if (name === "error") {
        finished = true;
        fail(`${data.message}. Reference ${data.trace_id}.`);
      }
    }
    if (!finished) fail("The connection closed before the answer was complete.");
  } catch (error) {
    if (error.status === 401) showSignIn("Your session ended. Sign in again.");
    else fail(error.status ? error.message : "The service could not be reached.");
  } finally {
    setBusy(false);
  }
}

/* Composer, menu and theme */

const box = $("question");
const grow = () => {
  box.style.height = "auto";
  box.style.height = `${box.scrollHeight}px`;
};
box.addEventListener("input", grow);
box.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});

$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = box.value.trim();
  if (!question || busy) return;
  box.value = "";
  grow();
  ask(question);
});

$("new").addEventListener("click", () => {
  closeSource();
  toggleMenu(false);
  box.focus();
  $("scroller").scrollTop = $("scroller").scrollHeight;
});

function toggleMenu(open) {
  $("sidebar").classList.toggle("open", open);
  $("menu").setAttribute("aria-expanded", String(open));
}
$("menu").addEventListener("click", () => toggleMenu(!$("sidebar").classList.contains("open")));
$("scroller").addEventListener("click", () => toggleMenu(false));

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("theme").textContent = theme === "dark" ? "Light theme" : "Dark theme";
}
setTheme(localStorage.getItem("theme") ||
  (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
$("theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("theme", next);
  setTheme(next);
});

if (token) showApp().catch(() => showSignIn());
else showSignIn();
