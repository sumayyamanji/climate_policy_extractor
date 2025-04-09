import json

with open("data/ground_truth.json") as f:
    truth = json.load(f)

para_ids = {p.get("paragraph_id") for p in truth if p.get("paragraph_id")}
print(f"🧾 Ground truth contains {len(para_ids)} unique paragraph_id values.")
print("📄 Sample IDs:", list(para_ids)[:5])


from climate_policy_extractor.models import get_db_session, PolicyExtraction

session = get_db_session("postgresql://climate:climate@localhost:5433/climate")
extracted_para_ids = {
    row.paragraph_id for row in session.query(PolicyExtraction.paragraph_id).distinct()
    if row.paragraph_id is not None
}
print(f"📥 Extracted contains {len(extracted_para_ids)} unique paragraph_id values.")
print("📄 Sample IDs:", list(extracted_para_ids)[:5])

overlap = para_ids & extracted_para_ids
print(f"🔁 Matching paragraph_id values: {len(overlap)}")

