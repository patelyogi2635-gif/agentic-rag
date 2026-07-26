"""
Ragas evaluation runner.

Run this with the DEDICATED eval venv (see requirements-eval.txt in
this same directory), NOT the main app's venv — they have conflicting
langchain-core pins. See that file's header comment for why.

Loads the golden dataset, runs each question through the REAL agent
(the same app.agent.graph.run_agent used in production), collects the
retrieved context + final answer, and scores the batch against four
Ragas metrics:
  - context_precision: are the retrieved chunks actually relevant?
  - context_recall: did retrieval find what's needed to answer?
  - faithfulness: does the answer stick to what the context supports?
  - answer_relevancy: does the answer actually address the question?

The "second system" (Pymetrics) example is a deliberate regression
case — as of Phase 3 debugging, retrieval/reranking under-scores this
table-derived content, so its context_recall is expected to be poor.
That's the number to watch as retrieval/chunking improvements are
tried — this eval turns a one-off manual finding into a repeatable,
trackable measurement.

NOTE ON QUOTA: the judge LLM (Groq) makes several calls per question
per metric — running this full eval consumes meaningfully more Groq
tokens than a single chat request. Don't run this back-to-back with
heavy manual testing on the same day's quota.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import Dataset
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig

from app.agent.graph import run_agent
from app.config import settings

GOLDEN_DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
REPORT_PATH = Path(__file__).parent / "eval_report.json"

METRICS = [context_precision, context_recall, faithfulness, answer_relevancy]
METRIC_NAMES = [m.name for m in METRICS]


def load_golden_dataset() -> list[dict]:
    with open(GOLDEN_DATASET_PATH) as f:
        return json.load(f)


def run_agent_on_dataset(golden: list[dict]) -> dict:
    """Runs the real agent on every golden question — no mocking. This
    is what makes the eval meaningful: it exercises retrieval, routing,
    and synthesis exactly as they run in production."""
    user_inputs, retrieved_contexts_list, responses, references = [], [], [], []

    for item in golden:
        print(f"Running: {item['question'][:70]}...")
        result = run_agent(query=item["question"])

        contexts = [chunk.text for chunk in result.get("document_chunks", [])]
        contexts += [r["content"] for r in result.get("web_results", [])]
        if not contexts:
            # Ragas requires a non-empty list per row even when nothing
            # was retrieved — an empty string is a legitimate "found
            # nothing" signal that still lets context_recall score 0
            # correctly, rather than crashing the whole batch.
            contexts = [""]

        user_inputs.append(item["question"])
        retrieved_contexts_list.append(contexts)
        responses.append(result.get("answer", ""))
        references.append(item["ground_truth"])

    return {
        "user_input": user_inputs,
        "retrieved_contexts": retrieved_contexts_list,
        "response": responses,
        "reference": references,
    }


def main() -> None:
    golden = load_golden_dataset()
    print(f"Loaded {len(golden)} golden examples\n")

    data = run_agent_on_dataset(golden)
    dataset = Dataset.from_dict(data)

    # Judge LLM is OpenRouter, not Groq — deliberately separate from
    # whatever quota the app itself used today. Ragas makes several
    # judge calls PER question PER metric (way more volume than a
    # single chat request), so sharing Groq's quota with the eval
    # process is a fast way to exhaust it, as today's run demonstrated.
    judge_llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=settings.openrouter_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            temperature=0,
        )
    )
    # Some Ragas metrics (answer_relevancy, and context_precision in some
    # modes) need an embeddings model, not just a judge LLM. Ragas
    # defaults to OpenAI embeddings if none is passed explicitly, which
    # fails without OPENAI_API_KEY — reusing the same local model already
    # running the production app avoids needing a third API key here.
    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=settings.embedding_model)
    )

    print("\nScoring with Ragas (this makes several judge-LLM calls per question)...")
    run_config = RunConfig(timeout=180, max_workers=2)
    result = evaluate(
        dataset=dataset,
        metrics=METRICS,
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=run_config,
    )

    df = result.to_pandas()

    print("\n=== Per-question scores ===")
    print(df[["user_input", *METRIC_NAMES]].to_string(index=False))

    print("\n=== Aggregate scores ===")
    aggregate = {}
    for metric in METRIC_NAMES:
        score = float(df[metric].mean())
        aggregate[metric] = score
        print(f"  {metric}: {score:.3f}")

    report = {"aggregate": aggregate, "per_question": df.to_dict(orient="records")}
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nFull report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()