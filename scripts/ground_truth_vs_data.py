import json
from climate_policy_extractor.models import get_db_session, PolicyExtraction

# Connect to DB
session = get_db_session("postgresql://climate:climate@localhost:5433/climate")

# Fetch sample rows from your extractions
rows = session.query(PolicyExtraction).limit(100).all()

# Convert to ground truth structure
ground_truth = []

for row in rows:
    # Ensure each entry has a paragraph_id — if not, skip
    if row.paragraph_number is None or row.source_file is None:
        continue

    paragraph_id = f"{row.source_file}_p{row.paragraph_number}"

    ground_truth.append({
        "target_type": row.target_type or "unknown",
        "target_value": row.target_value or 0.0,
        "target_year": row.target_year or 2030,
        "target_unit": row.target_unit or "unknown",
        "paragraph_id": paragraph_id
    })

# Save to JSON
output_path = "data/ground_truth.json"
with open(output_path, "w") as f:
    json.dump(ground_truth, f, indent=2)

print(f"✅ Saved {len(ground_truth)} entries to {output_path}")
