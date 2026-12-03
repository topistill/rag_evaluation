"""Evaluate the LiteratureExplorer RAG endpoint with Ragas.

Steps (all cached, safe to re-run):
  python evals.py probe "What is WOLF?"            # look at raw response shapes (2 requests)
  python evals.py collect --testset data/testset.csv
  python evals.py score   --testset data/testset.csv --judge large

Test set CSV columns:
  id, question, question_type, answerable (yes/no), reference, source_doc
  (reference may be empty for unanswerable questions)
"""

import argparse
import asyncio
import csv
import json
import math
import os
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from rag import EndpointClient, extract_answer, extract_contexts  # noqa: E402


# ----------------------------------------------------------------- helpers
def read_testset(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["answerable"] = (r.get("answerable") or "yes").strip().lower() in ("yes", "true", "1")
    return rows


def is_nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


# ----------------------------------------------------------------- probe
def cmd_probe(args):
    client = EndpointClient(cache_path=args.cache, budget=args.budget)
    ctx = client.context(args.question)
    chat = client.chat(args.question)
    for name, rec in (("/v1/context", ctx), ("/v1/chat/completions", chat)):
        print(f"\n=== {name}: status={rec['status']} latency={rec['latency_s']}s ===")
        print(json.dumps(rec["response"], indent=2, ensure_ascii=False)[:3000])
    ctxs = extract_contexts(ctx)
    print("\nExtracted contexts:", None if ctxs is None else f"{len(ctxs)} chunks")
    print("Extracted answer  :", (extract_answer(chat) or "None")[:200])
    if ctxs is None:
        print("-> Adapt extract_contexts() in rag.py to the structure shown above.")


# ----------------------------------------------------------------- collect
def cmd_collect(args):
    client = EndpointClient(cache_path=args.cache, budget=args.budget)
    rows = read_testset(args.testset)

    def work(row):
        q = row["question"]
        c = client.context(q)
        a = client.chat(q)
        return row["id"], c["status"], a["status"]

    # at most 2 parallel workers (the rules allow 2-3)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for rid, cs, as_ in pool.map(work, rows):
            print(f"{rid}: context={cs} chat={as_}")
    print(f"\nRequests used so far (incl. retries): {client.attempts_used} / {client.budget}")


# ----------------------------------------------------------------- score
def build_judge(which):
    from openai import AsyncOpenAI
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory

    client = AsyncOpenAI(
        api_key=os.environ["LEHMUS_API_KEY"],
        base_url=os.environ["LEHMUS_BASE_URL"],
        timeout=180,
    )
    model = os.environ["LEHMUS_JUDGE_MODEL" if which == "large" else "LEHMUS_SMALL_MODEL"]
    llm = llm_factory(model, provider="openai", client=client)
    embeddings = OpenAIEmbeddings(client=client, model=os.environ["LEHMUS_EMBED_MODEL"])
    return llm, embeddings


async def score_all(rows, client, llm, embeddings, workers, done=None, on_row=None):
    done = done or {}
    from ragas.metrics import DiscreteMetric
    from ragas.metrics.collections import (
        AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness,
    )

    faith = Faithfulness(llm=llm)
    relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings)
    precision = ContextPrecision(llm=llm)
    recall = ContextRecall(llm=llm)
    # Custom check: does the system decline to answer? (fits unanswerable / out-of-scope questions)
    abstain = DiscreteMetric(
        name="abstains",
        prompt=(
            "Does the response decline to answer, or state that the needed information is not "
            "available or not covered? Answer 'refuses' if it declines or says it does not know, "
            "and 'answers' if it gives a substantive answer.\n"
            "Question: {question}\nResponse: {response}"
        ),
        allowed_values=["refuses", "answers"],
    )

    sem = asyncio.Semaphore(workers)

    async def run(name, coro_fn, out, err):
        async with sem:
            try:
                res = await coro_fn()
                v = res.value
                out[name] = float(v) if isinstance(v, (int, float)) else v
                if is_nan(out[name]):
                    err.append(f"{name}: NaN")
            except Exception as e:  # keep going; NaNs are counted and reported, not dropped
                out[name] = None
                err.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")

    async def one(row):
        if row["id"] in done:  # already scored without errors in an earlier run
            return done[row["id"]]
        q = row["question"]
        ctx_rec = client.lookup("/v1/context", {"query": q})
        chat_rec = client.lookup(
            "/v1/chat/completions", {"messages": [{"role": "user", "content": q}]}
        )
        contexts, answer = extract_contexts(ctx_rec), extract_answer(chat_rec)
        out = {
            "id": row["id"], "question_type": row.get("question_type", ""),
            "answerable": row["answerable"], "question": q, "response": answer,
            "n_contexts": None if contexts is None else len(contexts),
            "chat_status": chat_rec and chat_rec["status"],
            "context_status": ctx_rec and ctx_rec["status"],
        }
        err = []
        if answer is None:
            err.append("no answer in cache (collect failed or error response)")
        else:
            tasks = [run("abstains", lambda: abstain.ascore(llm=llm, question=q, response=answer), out, err)]
            if row["answerable"] and contexts:
                tasks += [
                    run("faithfulness", lambda: faith.ascore(user_input=q, response=answer, retrieved_contexts=contexts), out, err),
                    run("answer_relevancy", lambda: relevancy.ascore(user_input=q, response=answer), out, err),
                ]
                if row.get("reference"):
                    tasks += [
                        run("context_precision", lambda: precision.ascore(user_input=q, reference=row["reference"], retrieved_contexts=contexts), out, err),
                        run("context_recall", lambda: recall.ascore(user_input=q, reference=row["reference"], retrieved_contexts=contexts), out, err),
                    ]
            elif row["answerable"]:
                err.append("no contexts extracted; context-based metrics skipped")
            await asyncio.gather(*tasks)
        out["errors"] = " | ".join(err)
        if on_row:
            on_row(out)  # persist immediately, so an interrupted run loses nothing
        return out

    return await asyncio.gather(*(one(r) for r in rows))


def summarize(results):
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    print("\n=== Mean scores by question type (NaN/missing excluded, counted separately) ===")
    groups = defaultdict(list)
    for r in results:
        groups[r["question_type"] or "all"].append(r)
        groups["ALL"].append(r)
    for g, rs in sorted(groups.items()):
        parts = []
        for m in metrics:
            vals = [r[m] for r in rs if not is_nan(r.get(m))]
            nans = sum(1 for r in rs if m in r and is_nan(r[m]))
            if vals or nans:
                parts.append(f"{m}={statistics.mean(vals):.2f} (n={len(vals)}, NaN={nans})" if vals
                             else f"{m}=n/a (NaN={nans})")
        print(f"[{g}] n={len(rs)}  " + "  ".join(parts))
    un = [r for r in results if not r["answerable"] and r.get("abstains")]
    if un:
        ok = sum(1 for r in un if r["abstains"] == "refuses")
        print(f"\nUnanswerable questions correctly declined: {ok}/{len(un)}")
    an = [r for r in results if r["answerable"] and r.get("abstains")]
    if an:
        wrong = sum(1 for r in an if r["abstains"] == "refuses")
        print(f"Answerable questions wrongly declined (over-refusal): {wrong}/{len(an)}")
    print(f"Rows with errors/NaNs: {sum(1 for r in results if r['errors'])}/{len(results)}")


def cmd_score(args):
    client = EndpointClient(cache_path=args.cache, budget=args.budget)  # cache only; no calls here
    rows = read_testset(args.testset)
    llm, embeddings = build_judge(args.judge)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"scores_{args.judge}.jsonl"
    done = {}
    if cache_path.exists() and not args.rescore:
        for line in cache_path.open(encoding="utf-8"):
            r = json.loads(line)
            if not r.get("errors"):  # rows with errors/NaNs are retried
                done[r["id"]] = r
    print(f"Reusing {len(done)} previously scored rows; scoring the rest with the {args.judge} judge.")

    def save(row):
        with cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    results = asyncio.run(score_all(rows, client, llm, embeddings, args.workers, done, save))
    out_path = out_dir / f"scores_{args.judge}.csv"
    fields = ["id", "question_type", "answerable", "question", "response", "n_contexts",
              "context_status", "chat_status", "faithfulness", "answer_relevancy",
              "context_precision", "context_recall", "abstains", "errors"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    summarize(results)
    print(f"\nPer-question scores written to {out_path}")


# ----------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cache", default="data/raw_responses.jsonl")
    common.add_argument("--budget", type=int, default=950, help="max endpoint requests incl. retries")

    sp = sub.add_parser("probe", parents=[common]); sp.add_argument("question"); sp.set_defaults(fn=cmd_probe)
    sc = sub.add_parser("collect", parents=[common]); sc.add_argument("--testset", required=True); sc.set_defaults(fn=cmd_collect)
    ss = sub.add_parser("score", parents=[common]); ss.add_argument("--testset", required=True)
    ss.add_argument("--judge", choices=["large", "small"], default="large")
    ss.add_argument("--workers", type=int, default=4, help="parallel judge calls")
    ss.add_argument("--rescore", action="store_true", help="ignore earlier scores and judge everything again")
    ss.add_argument("--out", default="results"); ss.set_defaults(fn=cmd_score)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
