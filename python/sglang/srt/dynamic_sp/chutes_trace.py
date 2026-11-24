"""Build a JSON-lines dataset from the Chutes production trace for prepare_workload.

The trace (harvardMadsys/chutes_metadata) records each request's start time and
token counts but no text, so every record gets a random PG19 passage that
prepare_workload --length-column cuts to the recorded input length. Records are
one model's consecutive generation requests from a start shard, in trace order;
the run_dynamic_sp.py chutes preset replays them with --arrival-pattern trace.

  python -m sglang.srt.dynamic_sp.chutes_trace \\
      --output ~/data/datasets/chutes_deepseek_r1.jsonl
"""

import argparse
import json
import random
from datetime import timezone
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

DATASETS = Path.home() / "data/datasets"
# PG19 averages 4.25 characters per Qwen3 or Llama 3 token, 3.6 in the densest
# book; 8 leaves margin so a passage never runs short of its token count.
CHARS_PER_TOKEN = 8
# Arbitrary; enough distinct PG19 text that passages rarely overlap.
FILLER_CHARS = 32_000_000


def _chute_id(trace_dir, chute):
    """The chute_id of a model name in chute_models, or chute itself."""
    models = pq.read_table(
        trace_dir / "chute_models.parquet", columns=["chute_id", "name"]
    ).to_pylist()
    return {model["name"]: model["chute_id"] for model in models}.get(chute, chute)


def _requests(trace_dir, chute_id, start, count, max_tokens):
    """The chute's next count generation requests from start (shard, row group)."""
    shard, row_group = start
    first = f"train-{shard:05d}-of-00045.parquet"
    paths = sorted(
        path for path in (trace_dir / "trace").glob("train-*.parquet")
        if path.name >= first
    )
    if not paths or paths[0].name != first:
        raise FileNotFoundError(f"{trace_dir / 'trace' / first} is not downloaded")
    requests, skipped = [], 0
    for path in paths:
        file = pq.ParquetFile(path)
        for group in range(row_group if path.name == first else 0, file.num_row_groups):
            table = file.read_row_group(
                group,
                columns=["chute_id", "function_name", "started_at", "it", "ot"],
            )
            mask = pc.and_(
                pc.equal(table["chute_id"], chute_id),
                pc.not_equal(table["function_name"], "embed"),
            )
            for row in table.filter(mask).to_pylist():
                # Two tokens at least, so a BOS token still leaves room for text.
                if row["it"] is None or not 2 <= row["it"] <= max_tokens:
                    skipped += 1
                    continue
                requests.append(row)
                if len(requests) == count:
                    return requests, skipped
    raise ValueError(f"Only {len(requests)} requests of {chute_id} after {first}")


def _filler(path):
    """PG19 book text, FILLER_CHARS characters at least."""
    texts, size = [], 0
    with open(path) as stream:
        for line in stream:
            texts.append(json.loads(line)["text"])
            size += len(texts[-1])
            if size >= FILLER_CHARS:
                return " ".join(texts)
    raise ValueError(f"{path} has fewer than {FILLER_CHARS} characters")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--trace-dir", type=Path, default=DATASETS / "chutes_trace/data"
    )
    parser.add_argument(
        "--chute",
        default="deepseek-ai/DeepSeek-R1",
        help="Model name in chute_models.parquet, or a chute_id",
    )
    parser.add_argument("--shard", type=int, default=10, help="First trace shard")
    parser.add_argument("--row-group", type=int, default=0, help="In --shard")
    parser.add_argument("--num-requests", type=int, default=1000)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=40959,
        help="Skip longer requests; 40959 fits Qwen3-8B with one output token",
    )
    parser.add_argument("--filler", type=Path, default=DATASETS / "pg19_train0.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    chute_id = _chute_id(args.trace_dir, args.chute)
    requests, skipped = _requests(
        args.trace_dir,
        chute_id,
        (args.shard, args.row_group),
        args.num_requests,
        args.max_tokens,
    )
    filler = _filler(args.filler)
    rng = random.Random(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for request in requests:
            chars = int(request["it"]) * CHARS_PER_TOKEN
            offset = rng.randrange(len(filler) - chars)
            record = {
                "text": filler[offset : offset + chars],
                # Aware, so prepare_workload's timestamps ignore the local zone.
                "started_at": request["started_at"]
                .replace(tzinfo=timezone.utc)
                .isoformat(),
                "input_tokens": int(request["it"]),
                "output_tokens": None if request["ot"] is None else int(request["ot"]),
                "function_name": request["function_name"],
            }
            stream.write(json.dumps(record) + "\n")
    span = (requests[-1]["started_at"] - requests[0]["started_at"]).total_seconds()
    tokens = sum(int(request["it"]) for request in requests)
    print(
        f"{args.output}: {len(requests)} requests of {args.chute} "
        f"({skipped} skipped), {tokens / len(requests):.0f} mean input tokens, "
        f"{span:.1f} s recorded span ({tokens / span:.0f} tokens/s), "
        f"replay at load L takes {tokens:,} / L seconds"
    )


if __name__ == "__main__":
    main()
