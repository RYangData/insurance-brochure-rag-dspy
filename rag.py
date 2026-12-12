"""The retrieval program: a two-hop "simplified Baleen" pipeline written in DSPy.

Each hop writes a search query from the question plus what has been retrieved so far,
fetches passages from Qdrant, and adds the new ones to the context. A final predictor
answers from the combined context.
"""
import json
from typing import Callable

import dspy


def deduplicate(items: list[str]) -> list[str]:
    seen, out = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


class QdrantRetriever:
    """Embeds the query and returns the text of the top-k chunks from a LlamaIndex-built Qdrant collection."""

    def __init__(self, client, collection_name: str, embed: Callable[[str], list[float]], k: int = 3):
        self.client, self.collection_name, self.embed, self.k = client, collection_name, embed, k

    def __call__(self, query: str, k: int | None = None) -> list[str]:
        hits = self.client.query_points(
            collection_name=self.collection_name, query=self.embed(query), limit=k or self.k
        ).points
        # LlamaIndex stores each node as JSON under "_node_content".
        return [json.loads(h.payload["_node_content"])["text"] for h in hits]


class GenerateSearchQuery(dspy.Signature):
    """Write a simple search query that will help answer a complex question.
    If part of the question is already answered by the context, focus the query on the part that isn't."""

    context = dspy.InputField(desc="may contain relevant facts")
    question = dspy.InputField()
    query = dspy.OutputField()


class GenerateAnswer(dspy.Signature):
    """Answer a customer's question about the insurance products described in the context."""

    context = dspy.InputField(desc="passages from the product brochures")
    question = dspy.InputField()
    answer = dspy.OutputField(
        desc="At most two sentences, grounded in the context. If the context does not answer the question, "
        "say so plainly and name the brochure most likely to cover it."
    )


class SimplifiedBaleen(dspy.Module):
    def __init__(self, retrieve: Callable[[str], list[str]], max_hops: int = 2):
        super().__init__()
        self.generate_query = [dspy.ChainOfThought(GenerateSearchQuery) for _ in range(max_hops)]
        self.retrieve = retrieve
        self.generate_answer = dspy.Predict(GenerateAnswer)
        self.max_hops = max_hops

    def forward(self, question: str):
        context: list[str] = []
        for hop in range(self.max_hops):
            query = self.generate_query[hop](context=context, question=question).query
            context = deduplicate(context + self.retrieve(query))
        pred = self.generate_answer(context=context, question=question)
        return dspy.Prediction(context=context, answer=pred.answer)


class BasicQA(dspy.Signature):
    """Answer the question with a short answer."""

    question = dspy.InputField()
    answer = dspy.OutputField()


def load_bootstrapped_demos(program: dspy.Module, path: str) -> int:
    """Attach the few-shot demos found by DSPy's BootstrapFewShot (see the notebook).

    The file was saved by an older DSPy release, so it is read by hand rather than with
    program.load(): keys like "generate_query[0]" map to predictors named
    "generate_query[0].predict", and the old "rationale" field is today's "reasoning".
    Returns the number of demos attached.
    """
    state = json.load(open(path))
    attached = 0
    for name, predictor in program.named_predictors():
        saved = state.get(name.removesuffix(".predict"))
        if not saved:
            continue
        demos = []
        for d in saved["demos"]:
            d = {k: v for k, v in d.items() if k != "augmented"}
            if "rationale" in d:
                d["reasoning"] = d.pop("rationale")
            demos.append(dspy.Example(**d))
        predictor.demos = demos
        attached += len(demos)
    return attached
