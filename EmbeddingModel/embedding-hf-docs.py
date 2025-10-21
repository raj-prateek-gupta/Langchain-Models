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
    "Germany is known for engineering excellence and precision."
]


doc_embedding = embedding.embed_documents(documents)

print(str(doc_embedding))



