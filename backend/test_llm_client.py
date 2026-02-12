"""Quick sanity-check for configured model API keys.

Run from the repo root:
  python3 -m backend.test_llm_client

Or specify models/prompts:
  python3 -m backend.test_llm_client --model openai/gpt-4o-mini --prompt "Say ok"
"""

from __future__ import annotations

import argparse
import asyncio

from .config import COUNCIL_MODELS
from .llm_client import query_models_parallel


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Test LLM provider connectivity.")
    p.add_argument(
        "--model",
        action="append",
        dest="models",
        help="Model id in '<provider>/<model>' form (repeatable). Defaults to COUNCIL_MODELS.",
    )
    p.add_argument(
        "--prompt",
        default="Reply with a single word: ok",
        help="Prompt to send to the model(s).",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-request timeout in seconds.",
    )
    return p.parse_args()


async def _amain(args: argparse.Namespace) -> int:
    models = args.models or COUNCIL_MODELS
    messages = [{"role": "user", "content": args.prompt}]

    results = await query_models_parallel(models, messages, timeout=args.timeout)

    any_success = False
    for model_id, resp in results.items():
        if resp is None:
            print(f"[FAIL] {model_id}")
            continue
        any_success = True
        preview = (resp.get("content") or "").strip().replace("\n", " ")
        if len(preview) > 120:
            preview = preview[:117] + "..."
        print(f"[ OK ] {model_id}: {preview}")

    return 0 if any_success else 2


def main() -> None:
    args = _parse_args()
    raise SystemExit(asyncio.run(_amain(args)))


if __name__ == "__main__":
    main()

