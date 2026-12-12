# Insurance brochure RAG with DSPy

A small retrieval-augmented chatbot that answers questions about two insurance product brochures. It is a personal project from April 2024, exploring three things together:

- parsing marketing PDFs full of tables with LlamaParse;
- multi-hop retrieval written as a DSPy program;
- letting DSPy's optimiser choose the few-shot examples instead of hand-writing prompts.

A Streamlit page sits on top.

The two sample documents are publicly available product brochures from Prudential Hong Kong: *PRUHealth Critical Illness Extended Care III* and *PRUHealth Critical Illness First Protect II*. I picked them because they are dense, table-heavy and similar enough that questions comparing them are hard. They are the insurer's public marketing documents and remain its copyright; they are included only as sample input. This project has no connection to the insurer, and nothing here is advice about its products.

## How it works

```
PDF brochures --LlamaParse (markdown)--> LlamaIndex nodes --OpenAI embeddings--> Qdrant
                                                                                   |
question --> [hop 1: write query -> retrieve 3] --> [hop 2: rewrite query -> retrieve 3] --> answer
              (DSPy ChainOfThought)                 (sees hop-1 passages)                  (DSPy Predict)
```

1. **Parsing (`index_pdfs.py`).** LlamaParse turns each brochure into markdown. A parsing instruction tells it to treat the title as the product name, keep section headers and preserve table structure. Plain PDF text extraction loses the benefit tables, and those tables are where most answers are. LlamaIndex chunks the markdown, embeds it with `text-embedding-3-small` and writes it to a Qdrant collection.
2. **Multi-hop retrieval (`rag.py`).** Questions often span both products ("how do the bonus structures differ…"). A single query tends to pull passages from only one brochure. So the program follows DSPy's "simplified Baleen" pattern:
   - Each of two hops writes a fresh search query from the question plus the passages retrieved so far.
   - The second hop can aim at whatever is still missing.
   - The final predictor answers from the combined, de-duplicated passages.
3. **Optimised prompts (`dspy_program/bootstrapped_demos.json`).** In the notebook, I wrote 15 question/answer pairs about the two brochures by hand: 9 for training and 6 held out. DSPy's `BootstrapFewShot` ran the pipeline on the training questions and kept the traces its metric accepted. The metric was the cosine similarity between the embeddings of the predicted and reference answers. Because any non-zero similarity counts as a pass, this was a loose filter. Those traces, plus labelled pairs, became the few-shot demos for each step. The app loads them at start-up.
4. **App (`app.py`).** Streamlit chat with two modes: RAG over the brochures, or the model alone with no retrieval for comparison.

The chat model is configurable:

| `LLM_PROVIDER` | Model | Credentials |
|---|---|---|
| `anthropic` (default) | `claude-sonnet-5-5` (override with `LLM_MODEL`) | `ANTHROPIC_API_KEY` |
| `bedrock` | `BEDROCK_MODEL_ID` (default `anthropic.claude-sonnet-5-5`) | standard AWS credential chain (`AWS_PROFILE`, `AWS_REGION`, …) |
| `openai` | `gpt-4-turbo` (the original 2024 setup) | `OPENAI_API_KEY` |

Embeddings always use OpenAI, so `OPENAI_API_KEY` is needed for indexing and for retrieval at question time. Parsing needs a LlamaCloud key.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill in the keys you need

docker run -p 6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
python index_pdfs.py          # parse + index the two brochures (once)
streamlit run app.py
```

Offline tests (no keys, no network): `pip install pytest && pytest tests`.

## Repo layout

```
app.py                         Streamlit chat
rag.py                         retriever, DSPy signatures, two-hop program, demo loader
index_pdfs.py                  LlamaParse -> LlamaIndex -> Qdrant
config.py                      environment-driven settings and model choice
dspy_program/bootstrapped_demos.json   few-shot demos chosen by BootstrapFewShot
data/                          the two public sample brochures
notebooks/experims_llama_parse_and_dspy.ipynb   the original experiments (outputs cleared)
tests/                         offline unit tests
```

## Limits

- **No real evaluation.** The 6-question held-out set and the cosine-similarity metric were enough to try out the optimiser, but too small and too loose to rank variants. The notebook's printed scores were inconsistent between runs, so none are quoted here.
- **The demos were chosen with GPT-4-turbo.** They are reused unchanged with Claude; re-running `BootstrapFewShot` for the chosen model would be the fair comparison.
- **The notebook targets an older stack.** It was written for `dspy-ai` 2.1 and `llama-index` 0.10 (for example `dspy.OpenAI`), so it records what was tried rather than running as-is.
- **The app code has been modernised.** It now targets DSPy 3.x and current LlamaIndex. The demos file is loaded by hand because the old save format differs, and only the offline tests have been run against these versions.
- **LlamaParse is deprecated.** The `llama-parse` package is deprecated in favour of LlamaIndex's new cloud SDK, though it still works.
- **Two documents only.** No chunk-level citations are shown to the user.

## Credits

- Sample documents: Prudential Hong Kong Limited, public product brochures. They remain its copyright and are not covered by this repo's licence.
- The multi-hop program follows the "simplified Baleen" example from the DSPy documentation.
- Libraries: [DSPy](https://github.com/stanfordnlp/dspy), [LlamaIndex / LlamaParse](https://github.com/run-llama), [Qdrant](https://qdrant.tech), [Streamlit](https://streamlit.io).

Code is MIT-licensed (see `LICENSE`).
