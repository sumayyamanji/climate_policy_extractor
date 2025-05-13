from sqlalchemy import create_engine, text
import pandas as pd

# Connect to your Postgres DB
DATABASE_URL = "postgresql://climate:climate@localhost:5433/climate"
engine = create_engine(DATABASE_URL)

def check_chunk_insertions():
    with engine.connect() as conn:
        print("🔍 Checking total number of chunks...")
        total_chunks = conn.execute(text("SELECT COUNT(*) FROM document_chunks")).scalar()
        print(f"✅ Total chunks in DB: {total_chunks:,}")

        print("\n🧩 Getting chunk count per document...")
        result = conn.execute(text("""
            SELECT doc_id, COUNT(*) AS chunk_count
            FROM document_chunks
            GROUP BY doc_id
            ORDER BY chunk_count ASC
        """))
        df = pd.DataFrame(result.fetchall(), columns=["doc_id", "chunk_count"])
        print(df.tail(10))  # Show 10 documents with most chunks

        print("\n⚠️ Checking for documents with 0 chunks...")
        docs_result = conn.execute(text("SELECT doc_id FROM documents"))
        all_docs = {row[0] for row in docs_result.fetchall()}
        chunked_docs = set(df["doc_id"])
        missing_docs = all_docs - chunked_docs

        if missing_docs:
            print(f"🚨 {len(missing_docs)} documents have 0 chunks:")
            for doc in sorted(missing_docs):
                print(f" - {doc}")
        else:
            print("✅ All documents have at least one chunk!")

        print("\n📊 Optional: breakdown by source_type")
        source_type_result = conn.execute(text("""
            SELECT doc_id, chunk_metadata->>'source_type' AS source_type, COUNT(*) AS count
            FROM document_chunks
            GROUP BY doc_id, source_type
            ORDER BY count DESC
        """))
        df_source = pd.DataFrame(source_type_result.fetchall(), columns=["doc_id", "source_type", "count"])
        print(df_source.head(10))

if __name__ == "__main__":
    check_chunk_insertions()
