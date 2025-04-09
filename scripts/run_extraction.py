import os
from tqdm import tqdm
from sqlalchemy import text
from dotenv import load_dotenv
import multiprocessing as mp
from functools import partial
from multiprocessing import get_context

from climate_policy_extractor.models import get_db_session, PolicyExtraction
from climate_policy_extractor.extraction import PolicyExtractor

# Load env variables
load_dotenv()

def get_filtered_chunks(session):
    return session.execute(text("""
        SELECT id, doc_id, content, page_number, paragraph_number, source_file
        FROM document_chunks
        WHERE chunk_metadata->>'language' = 'en'
          AND (
            (content ILIKE '%reduce%' AND content ILIKE '%emission%' AND content ILIKE '%2030%')
            OR (content ILIKE '%target%' AND content ILIKE '%climate%')
            OR (content ILIKE '%percent%' AND content ILIKE '%reduction%')
          )
          AND length(content) < 1500
        LIMIT 1000
    """)).fetchall()

# Global extractor (one per process)
extractor = None

def init_worker(database_url):
    global extractor
    extractor = PolicyExtractor(database_url=database_url)

def process_chunk(chunk):
    global extractor
    try:
        paragraph_id = f"{getattr(chunk, 'source_file', 'unknown')}_p{chunk.paragraph_number}"
        policies = extractor.extract_policies(chunk.content)

        if policies:
            # Inject paragraph_id into each policy
            for p in policies:
                p.paragraph_id = paragraph_id

            return [
                PolicyExtraction(
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.id,
                    target_type=p.target_type,
                    target_value=p.target_value,
                    target_unit=p.target_unit,
                    target_year=p.target_year,
                    conditions=p.conditions or [],
                    scope=p.scope,
                    sectors=p.sectors or [],
                    confidence=p.confidence,
                    page_number=chunk.page_number,
                    paragraph_number=chunk.paragraph_number,
                    source_file=getattr(chunk, 'source_file', None),
                    paragraph_id=p.paragraph_id
                ) for p in policies
            ]
    except Exception as e:
        print(f"⚠️ Error processing chunk {chunk.id}: {e}")
    return []

def main():
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("❌ DATABASE_URL environment variable not set")

    session = get_db_session(database_url)
    chunks = get_filtered_chunks(session)
    print(f"📦 Found {len(chunks)} filtered chunks")

    n_processes = max(1, mp.cpu_count() // 2)

    if len(chunks) < 100:
        print("⚠️ Small batch — processing serially.")
        all_results = [process_chunk(chunk) for chunk in tqdm(chunks, desc="🔍 Extracting")]
    else:
        print(f"🚀 Using {n_processes} processes")
        with get_context("spawn").Pool(
            processes=n_processes,
            initializer=init_worker,
            initargs=(database_url,)
        ) as pool:
            all_results = list(tqdm(pool.imap(process_chunk, chunks), total=len(chunks), desc="🔍 Extracting"))

    flat_results = [item for sublist in all_results for item in sublist if sublist]

    print(f"📥 Inserting {len(flat_results)} extractions into DB in batches...")
    BATCH_SIZE = 100
    for i in range(0, len(flat_results), BATCH_SIZE):
        batch = flat_results[i:i + BATCH_SIZE]
        session.bulk_save_objects(batch)
        session.commit()

    session.close()
    print("✅ Done.")

if __name__ == "__main__":
    main()
