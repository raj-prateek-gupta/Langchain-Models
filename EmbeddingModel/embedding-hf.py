from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

embedding = HuggingFaceEmbeddings(
  model="sentence-transformers/all-MiniLM-L6-v2",
  
)

documents = [
    "India is a land of diversity, innovation, and rich cultural heritage.",
    "United States is the powerhouse of technology, freedom, and opportunity.",
    "Japan is where tradition meets futuristic innovation.",
    "Germany is known for engineering excellence and precision.",
    "France is the heart of art, fashion, and fine cuisine.",
    "United Kingdom is a blend of royal legacy and modern influence.",
    "Canada is a peaceful nation surrounded by natural beauty.",
    "Australia is the land of adventure, wildlife, and endless sunshine.",
    "China is a global leader in manufacturing and innovation.",
    "Brazil is a vibrant country famous for football, carnival, and rainforests."
]

query = "Tell me about Japan"

doc_embedding = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

similarities = [float(s) for s in cosine_similarity([query_embedding], doc_embedding)[0]]


index, score = sorted(list(enumerate(similarities)), key=lambda x: x[1], reverse=True)[0]

print(query)
print(documents[index])
print("similarity score is:",score)


