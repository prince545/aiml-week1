from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "Virat Kohli is the best batsman",
    "MS Dhoni is a great captain",
    "Cricket is popular in India",
    "Python is used in data science",
    "Machine learning needs data",
    "Neural networks are inspired by brain",
    "Mumbai Indians won the IPL",
    "Bowling attack is important in cricket",
    "Deep learning is a subset of ML",
    "Rohit Sharma is an opener",
    "Data science uses statistics",
    "IPL is played every year",
    "AI can predict cricket scores",
    "Fast bowlers are dangerous",
    "Python is easy to learn",
    "Sachin Tendulkar is a legend",
    "Algorithms are used in AI",
    "T20 cricket is exciting",
    "Jupyter notebook is used for ML",
    "India has won two World Cups"
]

embeddings = model.encode(sentences)
print(f"Embeddings shape: {embeddings.shape}")
print("Semantic search ready! Type quit to exit\n")

while True:
    query_text = input("Search: ")
    if query_text == "quit": break
    
    query = model.encode([query_text])
    scores = cosine_similarity(query, embeddings)[0]
    top3 = np.argsort(scores)[::-1][:3]
    
    print("Top 3 results:")
    for i in top3:
        print(f"  {sentences[i]} (score: {scores[i]:.2f})")
    print()
