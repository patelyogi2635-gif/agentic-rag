from app.retrieval.hybrid_search import hybrid_search

results = hybrid_search(query="What does the document say about AI interview systems?")
print(f"Got {len(results)} candidates")
for r in results:
    print(f"  score={r.score:.3f} file={r.filename} p.{r.page_start}: {r.text[:80]}")