from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

reader = PdfReader("Machine Learning For Absolute Beginners.pdf")

text = ""
for page in reader.pages:
    text += page.extract_text()

# Split text into chunks
chunk_size = 500
overlap = 100
step = chunk_size - overlap
chunks = []

for i in range(0, len(text), step):
    chunk = text[i:i + chunk_size]
    if chunk:
        chunks.append(chunk)

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks)

embeddings = np.array(embeddings)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)


index.add(embeddings)

question = input("Ask a question: ")

query_embedding = model.encode([question])


k = 3
distances, indices = index.search(query_embedding, k)

print("\nRelevant text from PDF:\n")

for i in indices[0]:
    print(chunks[i])
    print("\n")