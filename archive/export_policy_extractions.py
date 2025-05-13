import os
import json
from dotenv import load_dotenv
from climate_policy_extractor.models import get_db_session, PolicyExtraction

load_dotenv()

def main():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise ValueError("DATABASE_URL not set")

    session = get_db_session(db_url)
    rows = session.query(PolicyExtraction).all()

    print(f"📦 Exporting {len(rows)} policy extractions...")
    export_data = []
    for row in rows:
        export_data.append({
            "doc_id": row.doc_id,
            "chunk_id": row.chunk_id,
            "target_type": row.target_type,
            "target_value": row.target_value,
            "target_unit": row.target_unit,
            "target_year": row.target_year,
            "conditions": row.conditions,
            "scope": row.scope,
            "sectors": row.sectors,
            "confidence": row.confidence,
            "page_number": row.page_number,
            "paragraph_number": row.paragraph_number,
            "paragraph_id": row.paragraph_id,  # ✅ Crucial for evaluation
            "source_file": row.source_file
        })

    os.makedirs("exports", exist_ok=True)
    with open("exports/policy_extractions_backup.json", "w") as f:
        json.dump(export_data, f, indent=2)

    print("✅ Backup saved to exports/policy_extractions_backup.json")
    session.close()

if __name__ == "__main__":
    main()
