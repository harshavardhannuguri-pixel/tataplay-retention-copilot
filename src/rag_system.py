
from pathlib import Path

import chromadb
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICY_DIR = PROJECT_ROOT / "data" / "policies"


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character chunks."""
    chunks = []
    start = 0

    while start + overlap < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append((start, chunk))
        start += size - overlap

    return chunks


class PolicyRAG:
    """Retrieve policy chunks using TF-IDF vectors stored in ChromaDB."""

    def __init__(self):
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(
            name="tataplay_policies",
            metadata={"hnsw:space": "cosine"}
        )
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b\w+\b"
        )

    def build_index(self):
        """Read, chunk and index all policy text files."""
        documents = []
        ids = []
        metadatas = []

        for path in sorted(POLICY_DIR.glob("*.txt")):
            text = path.read_text(encoding="utf-8")

            for number, (start, chunk) in enumerate(chunk_text(text)):
                documents.append(chunk)
                ids.append(f"{path.stem}_{number}")
                metadatas.append({
                    "source": path.name,
                    "chunk": number,
                    "start": start
                })

        if not documents:
            raise ValueError(f"No policy text files found in {POLICY_DIR}")

        vectors = self.vectorizer.fit_transform(documents).toarray().tolist()

        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=vectors
        )

        print("Policy files:", len(list(POLICY_DIR.glob("*.txt"))))
        print("Total chunks:", len(documents))

    def retrieve(self, question, k=3):
        """Return the top matching chunks and cosine similarities."""
        query_vector = self.vectorizer.transform([question]).toarray().tolist()

        results = self.collection.query(
            query_embeddings=query_vector,
            n_results=min(k, self.collection.count())
        )

        retrieved = []

        for document, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            retrieved.append({
                "source": metadata["source"],
                "similarity": 1 - distance,
                "text": document
            })

        return retrieved


def main():
    """Build the policy index and test retrieval."""
    rag = PolicyRAG()
    rag.build_index()

    question = "What retention offer is available for a subscriber who wants to cancel?"

    print("\nTest question:", question)

    for item in rag.retrieve(question):
        print("\nSource:", item["source"])
        print("Similarity:", round(item["similarity"], 3))
        print("Text:", item["text"])


if __name__ == "__main__":
    main()
