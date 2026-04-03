from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

client = QdrantClient(host="localhost", port=6333)

# Delete old collection if exists
client.delete_collection("my_first_collection")

# Create fresh
client.create_collection(
    collection_name="my_first_collection",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
)

print("Collection created!")

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "AI is amazing",
    "Machine learning is powerful",
    "Pizza is tasty",
    "Cricket is popular in India",
    "Python is great for data science"
]

embeddings = model.encode(sentences)

client.upsert(
    collection_name="my_first_collection",
    points=[
        PointStruct(
            id=i,
            vector=embeddings[i].tolist(),
            payload={"text": sentences[i]}
        )
        for i in range(len(sentences))
    ]
)

print("Vectors stored in Qdrant!")

# Search in Qdrant
query = "tell me about artificial intelligence"
query_vector = model.encode(query).tolist()

results = client.query_points(
    collection_name="my_first_collection",
    query=query_vector,
    limit=3
)

print(f"\nQuery: {query}")
print("Top 3 results:")
for point in results.points:
    print(f"  Score: {point.score:.2f} — {point.payload['text']}")