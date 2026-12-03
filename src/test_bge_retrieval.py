import chromadb
from fastembed import TextEmbedding

# Load the same embedding model used during indexing
model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Connect to existing ChromaDB collection
client = chromadb.PersistentClient(path="data/processed/chroma_enron_poc")
collection = client.get_collection("enron_historical_emails")

# Test query
query = "Information about gas contracts and commercial arrangements"

# Generate query embedding
query_embedding = list(model.query_embed(query))[0].tolist()

# Retrieve top 5 historical emails
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5,
    include=["documents", "metadatas", "distances"]
)

for i in range(5):
    metadata = results["metadatas"][0][i]
    print(f"\n--- RESULT {i+1} ---")
    print("Distance:", round(results["distances"][0][i], 4))
    print("Subject:", metadata.get("subject"))
    print("Sender:", metadata.get("sender"))
    print("Date:", metadata.get("timestamp"))
    print("Content:", results["documents"][0][i][:500])
