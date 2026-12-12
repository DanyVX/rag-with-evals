"""Offline fixture benchmark. Measures pipeline wiring, never an LLM's accuracy."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

from ragx.chunk.core import Chunk, ChunkConfig
from ragx.chunk.tokenizer import WhitespaceTokenCodec
from ragx.eval.metrics import bootstrap_ci
from ragx.files import digest, write_json
from ragx.generate.providers import MockProvider
from ragx.index.bm25 import BM25Index
from ragx.ingest.incremental import incremental_ingest_directory
from ragx.pipeline import answer_with_context
from ragx.provenance import ROOT, environment

FIXTURES = ROOT / "tests" / "fixtures"


def benchmark(seed: int = 17) -> dict[str, Any]:
    replay = FIXTURES / "replay.json"
    cases = json.loads(replay.read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        output = work / "chunks.jsonl"
        result = incremental_ingest_directory(
            FIXTURES / "corpus",
            output_chunks=output,
            document_store=work / "documents.jsonl",
            manifest_path=work / "manifest.json",
            config=ChunkConfig(size=32, overlap=4),
            codec=WhitespaceTokenCodec(max_sequence_length=64),
            tokenizer_id="whitespace",
        )
        chunks = [Chunk.model_validate_json(line) for line in output.read_bytes().splitlines()]
    index = BM25Index(chunks)
    correct: list[float] = []
    latency: list[float] = []
    for case in cases:
        start = perf_counter()
        hits = index.search(case["question"], 2)
        retrieval_ms = 1000 * (perf_counter() - start)
        answer = answer_with_context(
            case["question"],
            hits,
            provider=MockProvider(case["response"]),
            retrieval_ms=retrieval_ms,
        )
        latency.append(1000 * (perf_counter() - start))
        if case["source"]:
            correct.append(float(bool(hits) and Path(hits[0].chunk.source).name == case["source"]))
            if (
                not answer.citations.valid
                or answer.citations.cited != [1]
                or (not hits or case["evidence"] not in hits[0].chunk.text)
            ):
                raise RuntimeError("Fixture evidence or citations changed")
        elif hits or not answer.abstained:
            raise RuntimeError("Missing-evidence fixture failed")
        if answer.answer != case["response"]:
            raise RuntimeError("Replay answer changed")
    if not all(correct):
        raise RuntimeError("Fixture retrieval regressed")
    return {
        "name": "offline-replay",
        "provider": "mock",
        "retriever": "bm25",
        "environment": environment(seed),
        "fixture_sha256": digest(replay),
        "chunks": result.chunks,
        "questions": len(cases),
        "metrics": {
            key: {
                "mean": sum(values) / len(values),
                "n": len(values),
                "ci95": list(bootstrap_ci(values, seed=seed)),
            }
            for key, values in {"hit@1": correct, "latency_ms": latency}.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/runs/smoke.json"))
    args = parser.parse_args()
    report = benchmark()
    write_json(args.output, report)
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
