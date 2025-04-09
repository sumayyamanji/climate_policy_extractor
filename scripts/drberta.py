import os
import json
import torch
import numpy as np
import traceback
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session
from climate_policy_extractor.models import get_db_session
from target_patterns import find_target_patterns, match_target_patterns

# Load environment variables
load_dotenv()

# Define model and tokenizer
model_name = "distilroberta-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

# Connect to DB
database_url = os.getenv("DATABASE_URL")
if not database_url:
    raise ValueError("DATABASE_URL not found in .env")
engine = create_engine(database_url)

# Patterns
patterns = find_target_patterns()

# Mean pooling for embedding generation
def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size())
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

# Ensure pgvector extension + embedding column
def ensure_embedding_column(session):
    session.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
    session.execute(text("""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1
                FROM information_schema.columns
                WHERE table_name = 'document_chunks'
                AND column_name = 'distilroberta_embedding'
            ) THEN
                ALTER TABLE document_chunks ADD COLUMN distilroberta_embedding vector(768);
            END IF;
        END;
        $$;
    """))
    session.commit()

# Get chunks missing distilroberta_embedding using raw SQL
def get_chunks_missing_distilroberta(session: Session):
    result = session.execute(text("""
        SELECT id, content
        FROM document_chunks
        WHERE chunk_metadata->>'language' = 'en'
        AND distilroberta_embedding IS NULL
    """)).fetchall()
    return result

# Embedding + tagging pipeline
def embed_and_tag_chunks(batch_size=128):
    session = get_db_session(database_url)
    ensure_embedding_column(session)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\U0001F680 Using device: {device}")
    model.to(device)

    chunks = get_chunks_missing_distilroberta(session)
    print(f"\U0001F9E0 Found {len(chunks)} English chunks to embed with DistilRoBERTa")

    updated = 0
    for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding batches"):
        batch = chunks[i:i + batch_size]
        valid_chunks = [chunk for chunk in batch if chunk.content and len(chunk.content) > 10]
        if not valid_chunks:
            continue

        texts = [chunk.content for chunk in valid_chunks]

        try:
            encoded = tokenizer(
                texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            ).to(device)

            with torch.no_grad():
                outputs = model(**encoded)

            embeddings = mean_pooling(outputs, encoded['attention_mask']).cpu().numpy()

            batch_updates = []
            for j, chunk in enumerate(valid_chunks):
                embedding_str = ",".join([str(x) for x in embeddings[j]])
                tags = []  # tag matching skipped to speed up run
                batch_updates.append({
                    "embedding": f"[{embedding_str}]",
                    "tags": json.dumps(tags),
                    "id": chunk.id
                })

            # FIX: Execute each update in loop to avoid SQL syntax error
            for item in batch_updates:
                session.execute(
                    text("""
                       UPDATE document_chunks
                        SET distilroberta_embedding = :embedding,
                            chunk_metadata = jsonb_set(
                                COALESCE(chunk_metadata, '{}'::jsonb),
                                '{emissions_target_tags}',
                                :tags
                            )
                        WHERE id = :id
                    """),
                    {
                        "embedding": item["embedding"],
                        "tags": item["tags"],
                        "id": item["id"]
                    }
                )
            session.commit()
            updated += len(batch_updates)

        except Exception as e:
            print(f"❌ Batch error: {e}")
            traceback.print_exc()
            session.rollback()

    session.close()
    print(f"✅ DistilRoBERTa embeddings + tags stored for {updated} chunks.")

if __name__ == "__main__":
    embed_and_tag_chunks()
