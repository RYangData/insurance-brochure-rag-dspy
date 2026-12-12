"""Streamlit chat over the indexed brochures. Run with: streamlit run app.py"""
import time

import dspy
import qdrant_client
import streamlit as st
from llama_index.embeddings.openai import OpenAIEmbedding

from config import COLLECTION_NAME, EMBEDDING_MODEL, QDRANT_URL, get_lm
from rag import BasicQA, QdrantRetriever, SimplifiedBaleen, load_bootstrapped_demos


@st.cache_resource
def build():
    dspy.configure(lm=get_lm())
    embed_model = OpenAIEmbedding(model=EMBEDDING_MODEL)
    retriever = QdrantRetriever(
        qdrant_client.QdrantClient(url=QDRANT_URL), COLLECTION_NAME, embed_model.get_query_embedding, k=3
    )
    rag = SimplifiedBaleen(retrieve=retriever)
    load_bootstrapped_demos(rag, "dspy_program/bootstrapped_demos.json")
    return rag, dspy.Predict(BasicQA)


rag, qa = build()

st.title("Insurance brochure chatbot")
st.caption("Answers questions about two public critical-illness product brochures.")
mode = st.sidebar.radio("Mode", ["RAG over the brochures", "Model only (no retrieval)"])

if "history" not in st.session_state:
    st.session_state.history = []
for role, text in st.session_state.history:
    st.chat_message(role).write(text)

if question := st.chat_input("Ask about the brochures..."):
    st.chat_message("user").write(question)
    st.session_state.history.append(("user", question))
    with st.status("Generating the answer...") as status:
        start = time.time()
        answer = (rag if mode.startswith("RAG") else qa)(question=question).answer
        status.update(label=f"Answered in {time.time() - start:.1f}s", state="complete", expanded=False)
    st.chat_message("assistant").write(answer)
    st.session_state.history.append(("assistant", answer))
