
import sys
from pathlib import Path

import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

import mock_llm
import llm_client
from llm_client import call_llm

POLICY_DIR = BASE_DIR / "data" / "policies"
EVAL_FILE = BASE_DIR / "data" / "raw" / "policy_eval.csv"
OUTPUT_FILE = BASE_DIR / "outputs" / "rag_eval.csv"

MODEL_NAME = "all-MiniLM-L6-v2"

# Similarity below this value is treated as insufficient evidence.
SIMILARITY_THRESHOLD = 0.32

FALLBACK_ANSWER = "I don't have enough information to answer that."


def chunk_text(text, chunk_size=400, overlap=60):
    """Split policy text into overlapping character chunks."""
    chunks = []
    start = 0
    step = chunk_size - overlap

    while start + overlap < len(text):
        chunk = text[start:start + chunk_size].strip()

        if chunk:
            chunks.append(chunk)

        start += step

    return chunks


def load_policy_chunks():
    """Load policy documents and attach source metadata."""
    documents = []

    for file_path in sorted(POLICY_DIR.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")

        for index, chunk in enumerate(chunk_text(text)):
            documents.append({
                "id": f"{file_path.stem}_{index}",
                "source": file_path.name,
                "chunk_id": index,
                "text": chunk
            })

    return documents


def build_vector_database(documents, embedding_model):
    """Create an in-memory ChromaDB collection using embeddings."""
    client = chromadb.Client()

    collection = client.create_collection(
        name="tataplay_policy",
        metadata={"hnsw:space": "cosine"}
    )

    texts = [item["text"] for item in documents]

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True
    ).tolist()

    collection.add(
        ids=[item["id"] for item in documents],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "source": item["source"],
                "chunk_id": item["chunk_id"]
            }
            for item in documents
        ]
    )

    return collection


def retrieve(question, collection, embedding_model, k=3):
    """Retrieve the top-k policy chunks using semantic similarity."""
    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    ).tolist()

    result = collection.query(
        query_embeddings=question_embedding,
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []

    for text, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0]
    ):
        retrieved.append({
            "text": text,
            "source": metadata["source"],
            "chunk_id": metadata["chunk_id"],
            "similarity": 1.0 - float(distance)
        })

    return retrieved


def main():
    """Run embedding-based RAG evaluation on policy questions."""
    documents = load_policy_chunks()

    print("Policy chunks:", len(documents))

    print("\nLoading SentenceTransformer model...")
    embedding_model = SentenceTransformer(MODEL_NAME)

    collection = build_vector_database(
        documents,
        embedding_model
    )

    print("ChromaDB collection created.")
    print("Stored chunks:", collection.count())

    questions = pd.read_csv(EVAL_FILE)

    mock_llm.reset()
    llm_client.recovered_rate_limits = 0

    results = []

    for index, row in questions.iterrows():
        question = str(row["question"])
        expected_file = str(row["expected_file"])
        expected_fact = str(row["expected_fact"])

        retrieved = retrieve(
            question,
            collection,
            embedding_model,
            k=3
        )

        top1 = retrieved[0]
        top3_sources = [item["source"] for item in retrieved]

        context = "\n\n".join(
            f"[{item['source']}] {item['text']}"
            for item in retrieved
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "POLICY ASSISTANT. Answer using ONLY the "
                    "provided context. Do not use outside knowledge. "
                    "If the answer is absent, say exactly: "
                    "I don't have enough information to answer that."
                )
            },
            {
                "role": "user",
                "content": (
                    f"CONTEXT:\n{context}\n\n"
                    f"QUESTION:\n{question}"
                )
            }
        ]

        # Check retrieval confidence before calling the LLM.
        if top1["similarity"] < SIMILARITY_THRESHOLD:
            answer = FALLBACK_ANSWER
            print(
                f"Question {index + 1}/{len(questions)}: "
                "Insufficient similarity - fallback used."
            )
        else:
            answer = call_llm(messages)
            print(
                f"Question {index + 1}/{len(questions)} completed."
            )

        results.append({
            "question": question,
            "expected_file": expected_file,
            "expected_fact": expected_fact,
            "answer": answer,
            "top1_source": top1["source"],
            "top1_similarity": top1["similarity"],
            "top3_contains_expected": expected_file in top3_sources,
            "top1_is_expected": top1["source"] == expected_file,
            "expected_fact_in_answer": (
                expected_fact.lower() in answer.lower()
            )
        })

    result_df = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_FILE, index=False)

    print("\nRAG EVALUATION COMPLETED")
    print("Questions:", len(result_df))
    print(
        "Top-3 expected source:",
        result_df["top3_contains_expected"].sum()
    )
    print(
        "Top-1 expected source:",
        result_df["top1_is_expected"].sum()
    )
    print(
        "Expected facts in answers:",
        result_df["expected_fact_in_answer"].sum()
    )
    print(
        "Fallback answers:",
        (result_df["answer"] == FALLBACK_ANSWER).sum()
    )
    print(
        "Recovered rate limits:",
        llm_client.recovered_rate_limits
    )
    print("Similarity threshold:", SIMILARITY_THRESHOLD)
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
