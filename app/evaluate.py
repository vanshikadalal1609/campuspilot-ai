import argparse
import json
import os
import sys
import time
from pathlib import Path
import pandas as pd
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_core import LocalRAG

ROOT = Path(__file__).resolve().parents[1]


def score_answer(row, result):
    answer = result["answer"].lower()
    if row.expected_behavior == "abstain":
        ok = result["abstained"] or any(token in answer for token in ["cannot find", "not in the document", "cannot determine", "will not guess"])
        return int(ok), int(not ok)
    keys = [x.strip().lower() for x in row.scoring_keywords_semicolon_separated.split(";") if x.strip()]
    matched = sum(key in answer for key in keys)
    return int(matched >= max(1, (len(keys) + 1) // 2)), 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=700)
    parser.add_argument("--run-name", default="baseline")
    args = parser.parse_args()
    questions = pd.read_csv(ROOT / "evaluation" / "test_questions.csv")
    process = psutil.Process(os.getpid())
    load_start = time.perf_counter()
    engine = LocalRAG(chunk_size=args.chunk_size)
    load_seconds = time.perf_counter() - load_start
    rows = []
    for row in questions.itertuples(index=False):
        start = time.perf_counter()
        result = engine.answer(row.question)
        latency = time.perf_counter() - start
        correct, unsupported = score_answer(row, result)
        rows.append({"question_id": row.question_id, "difficulty": row.difficulty, "answer": result["answer"],
                     "correct_proxy": correct, "unsupported_for_unanswerable": unsupported,
                     "abstained": result["abstained"], "latency_seconds": round(latency, 4),
                     "source_pages": ";".join(str(x["page"]) for x in result["sources"])})
    output_dir = ROOT / "evaluation" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / f"{args.run_name}_answers.csv", index=False)
    metrics = {"run_name": args.run_name, "chunk_size": args.chunk_size, "questions": len(df),
               "keyword_proxy_accuracy": float(df.correct_proxy.mean()),
               "mean_latency_seconds": float(df.latency_seconds.mean()),
               "model_load_seconds": load_seconds,
               "process_rss_mb_after_run": process.memory_info().rss / (1024 * 1024),
               "unanswerable_unsupported_rate": float(df.loc[df.difficulty == "unanswerable", "unsupported_for_unanswerable"].mean())}
    (output_dir / f"{args.run_name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
