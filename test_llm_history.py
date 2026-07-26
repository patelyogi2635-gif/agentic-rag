from app.agent.synthesis import build_synthesis_messages
from app.agent.llm import get_primary_llm, get_fallback_llm

state = {
    "query": "What about the second one?",
    "chat_history": [
        {"role": "user", "content": "What does the document say about evaluation methodology?"},
        {"role": "assistant", "content": "The document discusses a hybrid approach combining LLM and RAG scoring."},
    ],
    "memory_facts": [],
    "document_chunks": [],
    "web_results": [],
}
# Force a document_chunks entry so build_synthesis_messages doesn't short-circuit
from app.retrieval.hybrid_search import RetrievedChunk
state["document_chunks"] = [
    RetrievedChunk(text="dummy chunk", document_id="d1", filename="test.pdf", page_start=1, page_end=1, score=0.9)
]

messages = build_synthesis_messages(state)
print("=== Messages sent ===")
for m in messages:
    print(f"{type(m).__name__}: {m.content[:100]}")

print("\n=== Groq directly ===")
try:
    print(get_primary_llm().invoke(messages).content)
except Exception as e:
    print("GROQ FAILED:", e)

print("\n=== Gemini directly ===")
try:
    print(get_fallback_llm().invoke(messages).content)
except Exception as e:
    print("GEMINI FAILED:", e)