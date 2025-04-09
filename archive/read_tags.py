#!/usr/bin/env python3
"""
Script to read and display emissions target tags from the database.
"""
import os
import json
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

def main():
    # Load environment variables
    load_dotenv()
    database_url = os.getenv("DATABASE_URL")
    
    if not database_url:
        print("Error: DATABASE_URL not found in environment variables")
        return
    
    # Create database connection
    engine = create_engine(database_url)
    
    try:
        with engine.connect() as conn:
            # First, let's look at the raw chunk_metadata for a few rows
            print("\nSample chunk_metadata content:")
            result = conn.execute(text("""
                SELECT chunk_metadata
                FROM document_chunks
                WHERE chunk_metadata->'emissions_target_tags' IS NOT NULL
                LIMIT 5
            """))
            
            for row in result:
                print("\nMetadata:")
                print(json.dumps(row[0], indent=2))
            
            # Now let's try to get the tags directly
            print("\nTrying to get tags directly:")
            result = conn.execute(text("""
                SELECT chunk_metadata->'emissions_target_tags' as tags
                FROM document_chunks
                WHERE chunk_metadata->'emissions_target_tags' IS NOT NULL
                LIMIT 5
            """))
            
            for row in result:
                print("\nTags:")
                print(row[0])
            
            # Count documents with tags
            count_result = conn.execute(text("""
                SELECT COUNT(DISTINCT doc_id) as doc_count
                FROM document_chunks
                WHERE chunk_metadata->'emissions_target_tags' IS NOT NULL
            """))
            doc_count = count_result.scalar()
            print(f"\nNumber of documents with tags: {doc_count}")
            
    except Exception as e:
        print(f"Error accessing database: {e}")

if __name__ == "__main__":
    main() 