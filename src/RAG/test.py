from src.RAG.retriever import get_vector_store, retrieve

retrieved_docs = retrieve(
    "har jag rätt till att få ersättning för min skada om jag hyr i andrahand?", k=3, filter={"section": "3"}, source="legislation"
)

retrieved_cases = retrieve(
    "har jag rätt till att få ersättning för min skada om jag hyr i andrahand?", k=3, source="cases", max_per_case=1, filter={"decision_date": {"$lt": 20200830}}
)

print(f"Retrieved {len(retrieved_docs)} documents:")
for i, doc in enumerate(retrieved_docs):
    print(f"Document {i + 1}:")
    print(f"doc_id : {doc.id}")
    print(f"Content: {doc.page_content}")
    print(f"Metadata: {doc.metadata}")
    print()

print(f"Retrieved {len(retrieved_cases)} cases:")
for i, case in enumerate(retrieved_cases):
    print(f"Case {i + 1}:")
    print(f"doc_id : {case.id}")
    print(f"Content: {case.page_content}")
    print(f"Metadata: {case.metadata}")
    print()