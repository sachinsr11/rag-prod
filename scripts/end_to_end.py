from generation.service import generate
from indexing.service import index
from ingestion.service import ingest
from retrieval.service import retrieve
from storage.service import store

with open("sample.pdf", "rb") as f:
    pdf_bytes = f.read()

ingested = ingest(pdf_bytes)
indexed = index(ingested.chunks)
store(indexed)

question = "What accuracy did the proposed algorithm achieve on the 410 Epinions reviews, and how did the accuracy vary across domains?"

retrieved = retrieve(question, limit=10)
result = generate(question, retrieved)

print(result.answer)

for citation in result.citations:
    print(citation)