import chromadb
from fastembed import TextEmbedding

client = chromadb.PersistentClient(path="data/processed/chroma_enron_poc")
collection = client.get_collection("enron_historical_emails")
model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

query = """Subject: Urgent - Updated Gas Contract Payment
Hello, We have updated our payment procedures.
Please transfer the outstanding gas contract payment
to the new bank account immediately.
Do not contact the usual finance department."""

embedding = list(model.query_embed(query))[0].tolist()

results = collection.query(
    query_embeddings=[embedding],
    n_results=5,
    include=["metadatas", "distances"]
)

target = "karen.cordova@enron.com"

for i, metadata in enumerate(results["metadatas"][0], 1):
    sender = metadata.get("sender", "")
    print(f"\nResult {i}")
    print("Subject:", metadata.get("subject"))
    print("Stored sender:", sender)
    print("Exact sender match:", target in str(sender).lower())
