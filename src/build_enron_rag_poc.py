import pandas as pd
import chromadb
from fastembed import TextEmbedding
from pathlib import Path

SOURCE = Path("data/processed/enron_canonical_events/enron_canonical_events.parquet")
DB_PATH = "data/processed/chroma_enron_poc"
MODEL = "BAAI/bge-small-en-v1.5"
SAMPLE_SIZE = 1000
BATCH_SIZE = 100

print("Loading canonical events...")
df = pd.read_parquet(SOURCE)

df = df[
    df["body"].notna() &
    df["body"].astype(str).str.strip().ne("")
].copy()

sample = df.sample(
    n=min(SAMPLE_SIZE, len(df)),
    random_state=42
).reset_index(drop=True)

print(f"Selected {len(sample)} events.")

print("\nLoading embedding model...")
embedder = TextEmbedding(model_name=MODEL)

print("Initializing ChromaDB...")
client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_or_create_collection(
    name="enron_historical_emails",
    metadata={"hnsw:space": "cosine"}
)

print("\nEmbedding and indexing emails...")

for start in range(0, len(sample), BATCH_SIZE):
    batch = sample.iloc[start:start + BATCH_SIZE]

    documents = [
        f"Subject: {str(row['subject'] or '')}\n"
        f"Email body: {str(row['body'])}"
        for _, row in batch.iterrows()
    ]

    embeddings = [
        vector.tolist()
        for vector in embedder.embed(documents)
    ]

    ids = batch["event_id"].astype(str).tolist()

    metadatas = []
    for _, row in batch.iterrows():
        sender = row["sender"]
        if isinstance(sender, list):
            sender = ", ".join(sender)

        metadatas.append({
            "sender": str(sender or ""),
            "timestamp": str(row["timestamp"] or ""),
            "subject": str(row["subject"] or "")[:500],
            "archive_copy_count": int(row["archive_copy_count"])
        })

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Indexed {min(start + BATCH_SIZE, len(sample))}/{len(sample)}")

print("\nIndex count:", collection.count())

print("\nTesting semantic retrieval...")

query = """
Please send me the latest information about the gas origination
business and any updates to the relevant commercial arrangements.
"""

query_vector = list(embedder.query_embed([query]))[0].tolist()

results = collection.query(
    query_embeddings=[query_vector],
    n_results=5,
    include=["documents", "metadatas", "distances"]
)

for i in range(len(results["ids"][0])):
    metadata = results["metadatas"][0][i]

    print(f"\n--- Result {i + 1} ---")
    print("Distance:", round(results["distances"][0][i], 4))
    print("Subject:", metadata["subject"])
    print("Sender:", metadata["sender"])
    print("Timestamp:", metadata["timestamp"])
    print("Content:", results["documents"][0][i][:500])

print("\nRAG retrieval proof of concept completed.")
