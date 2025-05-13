import os
import json
from tqdm import tqdm
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from climate_policy_extractor.models import get_db_session
from target_patterns import find_target_patterns, match_target_patterns

# Load environment variables
load_dotenv()

database_url = os.getenv("DATABASE_URL")
if not database_url:
    raise ValueError("DATABASE_URL not found in .env")
engine = create_engine(database_url)
patterns = find_target_patterns()

# Get all English-language chunks from DB
def get_chunks_to_tag(session):
    result = session.execute(text("""
        SELECT id, content
        FROM document_chunks
        WHERE chunk_metadata->>'language' = 'en'
    """)).fetchall()
    return result

def run_tag_only():
    session = get_db_session(database_url)
    chunks = get_chunks_to_tag(session)
    print(f"🔍 Found {len(chunks)} English chunks to tag.")

    updated = 0
    batch_updates = []

    for chunk in tqdm(chunks, desc="Tagging chunks"):
        tags = match_target_patterns(chunk.content, patterns)
        batch_updates.append({
            "tags": json.dumps(tags),
            "id": chunk.id
        })

    session.execute(
        text("""
            UPDATE document_chunks
            SET chunk_metadata = jsonb_set(
                COALESCE(chunk_metadata, '{}'::jsonb),
                '{"emissions_target_tags"}',
                :tags
            )
            WHERE id = :id
        """),
        batch_updates
    )
    session.commit()
    session.close()
    print(f"✅ Updated emissions tags for {len(batch_updates)} chunks.")

if __name__ == "__main__":
    run_tag_only()
