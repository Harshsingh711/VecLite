"""Ask a question: hybrid retrieval from the SQLite file, then a grounded, cited answer from Claude.

Answer generation uses the Anthropic Python SDK, which reads ANTHROPIC_API_KEY from the
environment. Without a key the script prints the retrieved passages (retrieval-only mode).

Examples:
  python ask.py "What did the Broncos' defense do in Super Bowl 50?"
  python ask.py "Who founded the University of Chicago?" --k 8 --model claude-sonnet-5-5
  python ask.py "What is the capital of Kenya?" --source simplewiki
"""
from __future__ import annotations

import argparse
import os
import textwrap

import common
from common import Embedder, Timer

DEFAULT_MODEL = "claude-haiku-5-5"

SYSTEM = (
    "You answer questions using only the numbered passages provided. "
    "Cite the passages that support each claim with bracketed numbers like [1] or [2][4]. "
    "If the passages do not contain the answer, say that you could not find it in the "
    "provided sources instead of using outside knowledge. Keep answers concise."
)

SHORT_SYSTEM = (
    "You answer questions using only the numbered passages provided. Reply with the shortest "
    "span of text from the passages that answers the question (usually a few words), followed by "
    "the citation of the passage it came from, e.g. 'Denver Broncos [2]'. No explanation. "
    "If no passage answers it, reply 'unknown'."
)


def have_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def format_context(passages) -> str:
    return "\n\n".join(
        f"<passage id=\"{i}\" title=\"{title}\" source=\"{source}\">\n{text}\n</passage>"
        for i, (_, title, source, text) in enumerate(passages, start=1)
    )


def generate(question: str, passages, *, model: str, short: bool = False, client=None):
    """Return (answer_text, usage). Raises anthropic errors to the caller."""
    import anthropic

    client = client or anthropic.Anthropic()
    user = f"{format_context(passages)}\n\nQuestion: {question}"
    resp = client.messages.create(
        model=model,
        max_tokens=4000,
        system=SHORT_SYSTEM if short else SYSTEM,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": user}],
    )
    if resp.stop_reason == "refusal":
        return "[model declined to answer]", resp.usage
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    return text, resp.usage


def retrieve(conn, emb, question, k, source=None):
    qvec = emb.embed_queries([question])[0]
    hits = common.hybrid_search(conn, question, qvec, k, source=source)
    rows = common.fetch_passages(conn, [h[0] for h in hits])
    return [rows[h[0]] for h in hits]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--db", default=str(common.DEFAULT_DB))
    ap.add_argument("--k", type=int, default=5, help="passages to retrieve (hybrid RRF)")
    ap.add_argument("--source", choices=["squad", "simplewiki"])
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Claude model (default {DEFAULT_MODEL}; "
                    "claude-sonnet-5-5 is the stronger option)")
    ap.add_argument("--retrieval-only", action="store_true")
    args = ap.parse_args()

    conn = common.connect(args.db)
    emb = Embedder(common.get_meta(conn, "model", common.DEFAULT_MODEL))
    with Timer() as t:
        passages = retrieve(conn, emb, args.question, args.k, args.source)
    print(f"Retrieved {len(passages)} passages (hybrid vector+BM25) in {t.elapsed * 1000:.0f} ms\n")
    for i, (pid, title, source, text) in enumerate(passages, start=1):
        print(f"[{i}] {title} ({source}, passage {pid})")
        print(textwrap.indent(textwrap.shorten(text, 400, placeholder=" ..."), "    "))
    print()

    if args.retrieval_only:
        return
    if not have_api_key():
        print("ANTHROPIC_API_KEY is not set - showing retrieval results only. "
              "Set the key to get a generated, cited answer.")
        return
    import anthropic

    try:
        with Timer() as t:
            answer, usage = generate(args.question, passages, model=args.model)
    except anthropic.AuthenticationError:
        print("Anthropic API rejected the key - showing retrieval results only.")
        return
    except anthropic.APIConnectionError as e:
        print(f"Could not reach the Anthropic API ({e}) - showing retrieval results only.")
        return
    except anthropic.APIStatusError as e:
        print(f"Anthropic API error {e.status_code}: {e.message} - showing retrieval results only.")
        return
    print(f"Answer ({args.model}, {t.elapsed:.1f}s, {usage.input_tokens} in / {usage.output_tokens} out tokens):\n")
    print(answer)


if __name__ == "__main__":
    main()
