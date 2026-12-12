[![CI](https://github.com/RYangData/insurance-brochure-rag-dspy/actions/workflows/ci.yml/badge.svg)](https://github.com/RYangData/insurance-brochure-rag-dspy/actions/workflows/ci.yml)

# Insurance brochure RAG with DSPy

A retrieval-augmented chatbot that answers questions about two table-heavy insurance product brochures. LlamaParse turns the PDFs into markdown, Qdrant stores the chunks, and a two-hop DSPy program writes its own search queries before answering, using few-shot demos picked by DSPy's `BootstrapFewShot` optimiser rather than hand-written prompts. A Streamlit page sits on top. It is a personal project from April 2024, since updated to DSPy 3.5 and current LlamaIndex, with the chat model switchable between Claude (default), Claude on Amazon Bedrock and OpenAI.

```mermaid
flowchart LR
    PDF[2 PDF brochures] -->|LlamaParse: markdown, tables kept| Nodes[LlamaIndex chunks]
    Nodes -->|OpenAI text-embedding-3-small| Q[(Qdrant)]
    Ask[Question] --> H1[Hop 1: write query<br/>ChainOfThought]
    H1 -->|top 3| Q
    Q --> H2[Hop 2: rewrite query<br/>sees hop-1 passages]
    H2 -->|top 3| Q
    Q --> A[Answer from de-duplicated passages<br/>Predict]
```

## Quickstart

Offline checks, from a fresh clone (no keys, no services; this is what CI runs):

```bash
git clone https://github.com/RYangData/insurance-brochure-rag-dspy.git
cd insurance-brochure-rag-dspy
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest -v tests        # 7 passed
```

The full app needs API keys and a running Qdrant. These steps have **not** been run end to end with the current code (see [Status](#status)):

```bash
cp .env.example .env             # set ANTHROPIC_API_KEY, OPENAI_API_KEY, LLAMA_CLOUD_API_KEY
docker run -p 6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
python index_pdfs.py             # parse and index the two brochures, once
streamlit run app.py
```

## How it works

1. **Parsing (`index_pdfs.py`).** LlamaParse converts each brochure to markdown with an instruction to treat the title as the product name and keep section headers and table structure. LlamaIndex chunks the markdown, embeds it and writes it to a Qdrant collection.
2. **Two-hop retrieval (`rag.py`).** `SimplifiedBaleen` runs two hops. Each hop writes a search query from the question plus the passages found so far and retrieves the top 3 chunks. The final predictor answers from the combined, de-duplicated passages in at most two sentences, and says so when the context does not cover the question.
3. **Bootstrapped demos (`dspy_program/bootstrapped_demos.json`).** In the notebook, 15 hand-written question/answer pairs were split 9 train / 6 held out. `BootstrapFewShot` ran the pipeline on the training questions and kept the traces its metric accepted. Each of the three predictors carries 9 demos (4 bootstrapped traces, 5 labelled pairs). The app loads them at start-up.
4. **App (`app.py`).** Streamlit chat with two modes: RAG over the brochures, or the model alone with no retrieval, for comparison.

| `LLM_PROVIDER` | Chat model | Credentials |
|---|---|---|
| `anthropic` (default) | `claude-sonnet-5-5` (override with `LLM_MODEL`) | `ANTHROPIC_API_KEY` |
| `bedrock` | `BEDROCK_MODEL_ID` (default `anthropic.claude-sonnet-5-5`) | standard AWS credential chain (`AWS_PROFILE`, `AWS_REGION`, ...) |
| `openai` | `gpt-4-turbo` (the original 2024 setup) | `OPENAI_API_KEY` |

Embeddings always use OpenAI, so `OPENAI_API_KEY` is needed for indexing and at question time. Parsing needs a LlamaCloud key.

## Key decisions

- **LlamaParse over plain PDF text extraction.** Most answers sit in benefit tables, and plain extraction flattens them. The parsing instruction asks LlamaParse to keep table structure as markdown.
- **Two hops instead of one query.** Questions that compare the products ("how do the bonus structures differ...") tend to pull passages from only one brochure with a single query. The second hop sees what was already retrieved and can aim at what is missing.
- **Optimised demos instead of a hand-tuned prompt.** The prompts are DSPy signatures and the few-shot examples come from `BootstrapFewShot`. The saved file is from an older DSPy release, so `load_bootstrapped_demos()` maps its format onto the current one (`rationale` to `reasoning`, renamed predictor keys) rather than re-bootstrapping with a different model.

## Testing

`tests/` runs without keys or network, on every push and pull request (Python 3.13, Ubuntu):

- `test_rag.py`: de-duplication keeps order; all 27 saved demos attach to the three predictors, with the old `rationale` field mapped to `reasoning`.
- `test_config.py`: `get_lm()` builds the right model id for each provider without credentials (no call is made); blank values copied from `.env.example` fall back to the defaults; an unknown provider is rejected.
- CI also byte-compiles every module, including `app.py` and `index_pdfs.py`, which need keys to run.

There is no answer-quality evaluation. The notebook's metric (cosine similarity between predicted and reference answer embeddings, on 6 held-out questions) was too small and too loose to rank variants, and its printed scores were inconsistent between runs, so none are quoted.

## Status

Only the offline tests above have been run against the current code. Not yet verified: indexing with LlamaParse, retrieval against a live Qdrant, any answer from Claude, Bedrock or OpenAI, and the Streamlit app end to end. The Bedrock model id default has not been checked against an account.

## Limits and next steps

- **No real evaluation.** Next step: a larger held-out set with an exact-match or LLM-judge metric, then compare one hop vs two and with vs without demos.
- **The demos were bootstrapped with GPT-4-turbo** and are reused unchanged with Claude. Re-running `BootstrapFewShot` for the chosen model would be the fair comparison.
- **The notebook targets the 2024 stack** (`dspy-ai` 2.1, `llama-index` 0.10), so it records what was tried rather than running as-is.
- **`llama-parse` is deprecated** in favour of LlamaIndex's newer cloud SDK, though it still installs.
- **Embeddings depend on OpenAI** even when Claude answers; a local embedding model would remove that key.
- **Two documents only**, and no chunk-level citations are shown to the user.

## Repo layout

```
app.py                  Streamlit chat
rag.py                  retriever, DSPy signatures, two-hop program, demo loader
index_pdfs.py           LlamaParse -> LlamaIndex -> Qdrant
config.py               environment-driven settings and model choice
dspy_program/           few-shot demos chosen by BootstrapFewShot
data/                   the two public sample brochures
notebooks/              the original experiments (outputs cleared)
tests/                  offline unit tests
```

## Credits

- Sample documents: *PRUHealth Critical Illness Extended Care III* and *PRUHealth Critical Illness First Protect II*, publicly available product brochures from Prudential Hong Kong Limited. They were picked because they are dense, table-heavy and similar enough that comparison questions are hard. They remain the insurer's copyright, are included only as sample input and are not covered by this repo's licence. This project has no connection to the insurer, and nothing here is advice about its products.
- The two-hop program follows the "simplified Baleen" example from the DSPy documentation.
- Libraries: [DSPy](https://github.com/stanfordnlp/dspy), [LlamaIndex / LlamaParse](https://github.com/run-llama), [Qdrant](https://qdrant.tech), [Streamlit](https://streamlit.io).

Code is MIT-licensed (see `LICENSE`).
