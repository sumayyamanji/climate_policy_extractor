"""
Evaluate vector search using extracted policies and ground-truth annotations.
"""

import sys
import os
import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
from climate_policy_extractor.models import get_db_session, PolicyExtraction
from climate_policy_extractor.extraction import ExtractedPolicy
from climate_policy_extractor.evaluation import PolicyEvaluator

# Load environment variables
load_dotenv()

EMISSIONS_TAGS = {"emissions_reduction", "net_zero", "intensity", "percentage_reduction"}

def fetch_extracted_policies(session, require_tag_match=False) -> List[ExtractedPolicy]:
    """Load extracted policies from the policy_extractions table."""
    extractions = session.query(PolicyExtraction).all()
    policies = []

    for row in extractions:
        try:
            if require_tag_match and row.target_type not in EMISSIONS_TAGS:
                continue
            policy = ExtractedPolicy(
                target_type=row.target_type,
                target_value=row.target_value,
                target_unit=row.target_unit,
                target_year=row.target_year,
                conditions=row.conditions,
                scope=row.scope,
                sectors=row.sectors,
                confidence=row.confidence,
                paragraph_id=row.paragraph_id,
            )
            policies.append(policy)
        except Exception as e:
            print(f"❌ Skipping invalid row in policy_extractions: {e}")
    return policies

def fetch_ground_truth(file_path="data/ground_truth.json", require_tag_match=False) -> List[dict]:
    """Load ground truth annotations from a JSON file."""
    if not os.path.exists(file_path):
        print(f"⚠️ Ground truth file '{file_path}' not found. Using fallback.")
        return [{
            "target_type": "emissions_reduction",
            "target_value": 40.0,
            "target_unit": "%",
            "target_year": 2030,
            "paragraph_id": "para-123",
            "page_number": 2
        }]

    with open(file_path, "r") as f:
        all_ground_truth = json.load(f)
        if require_tag_match:
            all_ground_truth = [gt for gt in all_ground_truth if gt["target_type"] in EMISSIONS_TAGS]
        return all_ground_truth

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--threshold', type=float, default=0.7, help='Similarity threshold')
    parser.add_argument('--level', type=str, default='document', choices=['document', 'page', 'paragraph'])
    parser.add_argument('--ground_truth', type=str, default='data/ground_truth.json', help='Ground truth JSON path')
    parser.add_argument('--require-tag-match', action='store_true', help='Only evaluate emissions-related targets')
    args = parser.parse_args()

    database_url = os.getenv('DATABASE_URL')
    if not database_url:
        raise ValueError("❌ DATABASE_URL environment variable not set")

    session = get_db_session(database_url)
    evaluator = PolicyEvaluator()

    print("📦 Fetching extracted policies from DB...")
    extracted = fetch_extracted_policies(session, require_tag_match=args.require_tag_match)

    print("📦 Loading ground truth annotations...")
    ground_truth = fetch_ground_truth(args.ground_truth, require_tag_match=args.require_tag_match)

    print(f"📊 Running {args.level}-level evaluation...")
    if args.level == 'document':
        metrics = [evaluator.evaluate_document(extracted, ground_truth, args.threshold)]
    elif args.level == 'page':
        page_numbers = sorted({p.get('page_number') for p in ground_truth if p.get('page_number')})
        metrics = evaluator.evaluate_page(extracted, ground_truth, page_numbers, args.threshold)
    elif args.level == 'paragraph':
        metrics = evaluator.evaluate_paragraph(extracted, ground_truth, args.threshold)

        # ✅ Print overlap between predicted and ground-truth paragraph IDs
        pred_ids = {p.paragraph_id for p in extracted if p.paragraph_id}
        gt_ids = {g['paragraph_id'] for g in ground_truth if 'paragraph_id' in g}
        overlap = pred_ids & gt_ids
        print(f"\n🔍 Overlap found in {len(overlap)} paragraph IDs:\n{sorted(list(overlap))}")

    # 📊 Save results
    df = pd.DataFrame([{
        'Level': m.level,
        'Precision': m.precision,
        'Recall': m.recall,
        'F1': m.f1_score,
        **(m.details or {})
    } for m in metrics])

    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/evaluation_summary.csv", index=False)

    if args.level == 'paragraph':
        plt.figure(figsize=(10, 6))
        sns.barplot(data=df, x='paragraph_id', y='F1')
        plt.xticks(rotation=45, ha='right')
        plt.title("Paragraph-Level F1 Scores")
        plt.tight_layout()
        plt.savefig("outputs/f1_paragraph_plot.png")
        plt.close()

    print("\n🔍 Evaluation Summary:")
    print(df)
    print("✅ Results saved to outputs/evaluation_summary.csv")

if __name__ == "__main__":
    main()
