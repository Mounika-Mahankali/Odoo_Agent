"""Create hosted provider vectors for Odoo documentation chunks, resumably."""

from __future__ import annotations

from api import embeddings, storage


def main() -> None:
    with storage.connect() as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute("ALTER TABLE odoo_doc_chunks ADD COLUMN IF NOT EXISTS embedding VECTOR(384)")
        db.execute("ALTER TABLE odoo_doc_chunks ADD COLUMN IF NOT EXISTS embedding_model TEXT")
        total = db.execute("SELECT count(*) AS n FROM odoo_doc_chunks").fetchone()["n"]
        remaining = db.execute(
            "SELECT count(*) AS n FROM odoo_doc_chunks WHERE embedding IS NULL OR embedding_model IS DISTINCT FROM %s",
            (embeddings.MODEL_ID,),
        ).fetchone()["n"]

    if total == 0:
        raise SystemExit("No documentation chunks found. Run the Odoo documentation ingest command first.")
    if remaining == 0:
        print(f"All {total} documentation chunks already have embeddings.")
        return

    print(f"Creating embeddings for {remaining} of {total} chunks using {embeddings.MODEL_ID}.")
    completed = 0
    while True:
        with storage.connect() as db:
            rows = db.execute(
                "SELECT chunk_id, content FROM odoo_doc_chunks WHERE embedding IS NULL OR embedding_model IS DISTINCT FROM %s ORDER BY chunk_id LIMIT %s",
                (embeddings.MODEL_ID, embeddings.BATCH_SIZE),
            ).fetchall()
        if not rows:
            break

        try:
            vectors = embeddings.embed_texts([row["content"] for row in rows], input_type="search_document")
        except (embeddings.EmbeddingConfigurationError, embeddings.EmbeddingProviderError) as error:
            raise SystemExit(str(error)) from error
        with storage.connect() as db:
            for row, vector in zip(rows, vectors):
                db.execute(
                    "UPDATE odoo_doc_chunks SET embedding = %s::vector, embedding_model = %s WHERE chunk_id = %s",
                    (embeddings.vector_literal(vector), embeddings.MODEL_ID, row["chunk_id"]),
                )
        completed += len(rows)
        print(f"Embedded {completed}/{remaining} chunks in this run.", flush=True)

    with storage.connect() as db:
        left = db.execute(
            "SELECT count(*) AS n FROM odoo_doc_chunks WHERE embedding IS NULL OR embedding_model IS DISTINCT FROM %s",
            (embeddings.MODEL_ID,),
        ).fetchone()["n"]
    print(f"Embedding complete. {total - left}/{total} chunks have vectors; {left} remain.")


if __name__ == "__main__":
    main()
