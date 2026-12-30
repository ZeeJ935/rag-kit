"""Measure speed and GPU memory on this machine. Run: uv run python scripts/bench_phase0.py"""

import gc
import json
import os
import random
import subprocess
import sys
import threading
import time
import tomllib
from datetime import datetime
from pathlib import Path

import torch
from dotenv import load_dotenv
from ollama import Client
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
EMBED_CHUNKS = 1000
EMBED_BATCH = 32
RERANK_BATCH = 16
RERANK_POOLS = (50, 100)
WORDS = (
    "policy report customer invoice contract section payment delivery system access review "
    "quarterly revenue process approval manager service security data retention schedule"
).split()


class GpuMemory:
    """Peak memory in GiB while the block runs. nvidia-smi sees every process, including Ollama."""

    def __init__(self, device: str, client: Client):
        self.device, self.client = device, client
        self.peak = 0.0
        self._stop = threading.Event()

    def _read(self) -> float:
        if self.device == "cuda":
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                encoding="utf-8",
            )
            return float(out.splitlines()[0]) / 1024
        # Unified memory: this process plus what Ollama holds. An approximation.
        ollama_bytes = sum(m.size_vram or 0 for m in self.client.ps().models)
        return (torch.mps.driver_allocated_memory() + ollama_bytes) / 1024**3

    def _poll(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._read())
            time.sleep(0.1)

    def __enter__(self):
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def free(device: str) -> None:
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def unload(client: Client) -> None:
    for model in client.ps().models:
        client.generate(model=model.model, keep_alive=0)
    while client.ps().models:
        time.sleep(0.5)


def make_chunks(tokenizer, count: int, tokens: int) -> list[str]:
    rng = random.Random(0)
    chunks = []
    for _ in range(count):
        text = " ".join(rng.choices(WORDS, k=tokens * 2))
        ids = tokenizer(text, add_special_tokens=False)["input_ids"][:tokens]
        chunks.append(tokenizer.decode(ids))
    return chunks


def main() -> None:
    load_dotenv(ROOT / ".env")
    cfg = tomllib.loads((ROOT / "config" / "models.toml").read_text(encoding="utf-8"))
    name = os.environ.get("RAG_PROFILE")
    if name not in cfg["profiles"]:
        sys.exit(f"Set RAG_PROFILE in .env to one of: {', '.join(cfg['profiles'])}")
    profile = cfg["profiles"][name]
    ingest_device, rerank_device = profile["ingest_device"], profile["rerank_device"]
    gpu = ingest_device
    llm, context = profile["llm"], cfg["llm"]["context_tokens"]
    tokens = cfg["chunking"]["target_tokens"]
    client = Client(host=os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    result = {"profile": name, "time": datetime.now().isoformat(timespec="seconds"), "llm": llm}

    unload(client)
    with GpuMemory(gpu, client) as idle:
        time.sleep(1)
    result["idle_gib"] = round(idle.peak, 2)

    # Ingest mode: embedder on the GPU, no LLM.
    with GpuMemory(gpu, client) as ingest:
        embedder = SentenceTransformer(
            cfg["embedder"]["name"], device=ingest_device, model_kwargs={"dtype": torch.float16}
        )
        chunks = make_chunks(embedder.tokenizer, EMBED_CHUNKS, tokens)
        embedder.encode_document(chunks[:EMBED_BATCH], batch_size=EMBED_BATCH)
        start = time.perf_counter()
        embedder.encode_document(chunks, batch_size=EMBED_BATCH)
        result["embed_chunks_per_s"] = round(EMBED_CHUNKS / (time.perf_counter() - start), 1)
    result["ingest_peak_gib"] = round(ingest.peak, 2)
    del embedder
    free(gpu)

    # Query mode: LLM and reranker loaded together, query embedder as the profile says.
    question = "What is the retention schedule for customer invoices?"
    passages = "\n\n".join(chunks[: (context - 2000) // tokens])
    prompt = f"{passages}\n\nDescribe the passages above in detail."
    options = {"num_ctx": context, "num_predict": cfg["llm"]["max_output_tokens"]}
    think = cfg["llm"]["thinking"]
    with GpuMemory(gpu, client) as query:
        client.generate(model=llm, prompt="OK", think=think, options=options, keep_alive="10m")
        embedder = SentenceTransformer(cfg["embedder"]["name"], device=profile["query_embed_device"])
        embedder.encode_query([question])
        reranker = CrossEncoder(
            cfg["reranker"]["name"], device=rerank_device, model_kwargs={"dtype": torch.float16}
        )
        reranker.predict([(question, chunks[0])])
        for pool in RERANK_POOLS:
            pairs = [(question, chunk) for chunk in chunks[:pool]]
            times = []
            for _ in range(3):
                start = time.perf_counter()
                reranker.predict(pairs, batch_size=RERANK_BATCH)
                times.append(time.perf_counter() - start)
            result[f"rerank_{pool}_s"] = round(sorted(times)[1], 2)
        answer = client.generate(model=llm, prompt=prompt, think=think, options=options, keep_alive="10m")
        result["llm_tokens_per_s"] = round(answer.eval_count / (answer.eval_duration / 1e9), 1)
        result["llm_prompt_tokens"] = answer.prompt_eval_count
        result["llm_prompt_read_s"] = round(answer.prompt_eval_duration / 1e9, 2)
        loaded = client.ps().models[0]
        result["llm_on_gpu_percent"] = round(100 * (loaded.size_vram or 0) / loaded.size)
    result["query_peak_gib"] = round(query.peak, 2)
    result["rerank_batch"], result["embed_batch"] = RERANK_BATCH, EMBED_BATCH
    unload(client)

    out = ROOT / "evals" / "results" / f"bench_phase0_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
