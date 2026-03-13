from pypdf import PdfReader
from gensim.models import Word2Vec
import faiss
import numpy as np

reader = PdfReader("Machine Learning For Absolute Beginners.pdf")

text = ""
for page in reader.pages:
    text += page.extract_text()

# Split into chunks
chunk_size = 500
overlap = 100
chunks = []

for i in range(0, len(text), chunk_size - overlap):
    chunks.append(text[i:i+chunk_size])

tokenized_chunks = [chunk.lower().split() for chunk in chunks]

model = Word2Vec(
    sentences=tokenized_chunks,
    vector_size=100,
    window=5,
    min_count=1,
    workers=4
)

# chunk to vector
def get_chunk_embedding(words):
    vectors = []
    
    for word in words:
        if word in model.wv:
            vectors.append(model.wv[word])
    
    if len(vectors) == 0:
        return np.zeros(100)
    
    return np.mean(vectors, axis=0)

embeddings = []

for chunk in tokenized_chunks:
    emb = get_chunk_embedding(chunk)
    embeddings.append(emb)

embeddings = np.array(embeddings).astype("float32")

# 🔹 normalize embeddings (important for cosine similarity)
faiss.normalize_L2(embeddings)

dimension = embeddings.shape[1]

# 🔹 use inner product index (works like cosine similarity)
index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

ques = input("Ask a question: ")

question_tokens = ques.lower().split()
query_embedding = get_chunk_embedding(question_tokens)
query_embedding = np.array([query_embedding]).astype("float32")

# 🔹 normalize query vector
faiss.normalize_L2(query_embedding)

k = 3
distances, indices = index.search(query_embedding, k)

print("\nRelevant text from PDF:\n")

for i in indices[0]:
    print(chunks[i])
    print("--------")