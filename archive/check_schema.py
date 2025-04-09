import os
from sqlalchemy import text
from climate_policy_extractor.models import get_db_session

def main():
    # Connect to the database
    database_url = os.getenv("DATABASE_URL", "postgresql://climate:climate@localhost:5433/climate")
    session = get_db_session(database_url)
    
    # Get column names
    result = session.execute(text("""
        SELECT column_name 
        FROM information_schema.columns 
        WHERE table_name = 'document_chunks'
    """)).fetchall()
    
    print("Columns in document_chunks table:")
    for row in result:
        print(f"- {row[0]}")
    
    # Check if paragraph_number exists
    if any(row[0] == 'paragraph_number' for row in result):
        print("\nparagraph_number column exists!")
    else:
        print("\nparagraph_number column does not exist.")
    
    # Check chunk_metadata structure
    sample = session.execute(text("""
        SELECT chunk_metadata 
        FROM document_chunks 
        WHERE chunk_metadata IS NOT NULL 
        LIMIT 1
    """)).scalar()
    
    if sample:
        print("\nchunk_metadata structure:")
        print(sample)
    
    session.close()

if __name__ == "__main__":
    main() 