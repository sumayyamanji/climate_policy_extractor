import os
import json
import numpy as np
from scripts.model_evaluation import ModelEvaluator
from climate_policy_extractor.models import DocChunk, get_db_session

def main():
    session = get_db_session("postgresql://climate:climate@localhost:5433/climate")
    model_evaluator = ModelEvaluator()

    # ----- 1. Embedding Evaluation -----
    queries = [
        "What is the country's 2030 emissions reduction target?",
        "What percentage of emissions will be reduced by 2030?",
        "What is the target for reducing greenhouse gas emissions by 2030?",
        "What is the planned reduction in emissions by 2030?",
        "What emissions reduction goal has been set for 2030?"
    ]

    relevant_chunks = []
    for q in queries:
        chunks = session.query(DocChunk).filter(
            DocChunk.content.ilike('%emissions%'),
            DocChunk.content.ilike('%target%')
        ).all()
        relevant_chunks.append([chunk.id for chunk in chunks])

    test_texts = [chunk.content for chunk in session.query(DocChunk).filter(
        DocChunk.content.ilike('%emissions%'),
        DocChunk.content.ilike('%target%')
    ).limit(5).all()]

    climate_terms = [
        "emissions", "mitigation", "reduction target", "greenhouse gases",
        "carbon dioxide", "climate change", "NDC", "Paris Agreement",
        "climate finance", "renewable energy"
    ]

    print("\nModel Evaluation Results\n" + "=" * 40)

    # Load climate understanding if already computed
    climate_understanding_path = "outputs/climate_understanding.json"
    if os.path.exists(climate_understanding_path):
        print("📦 Loading cached climate understanding from outputs/climate_understanding.json...")
        with open(climate_understanding_path, "r") as f:
            understanding = json.load(f)
    else:
        print("🧠 Generating climate understanding...")
        understanding = model_evaluator.analyze_climate_understanding(climate_terms)

    # Always recompute retrieval + efficiency (they're fast and lightweight)
    retrieval = model_evaluator.evaluate_retrieval(queries, relevant_chunks)
    efficiency = model_evaluator.evaluate_efficiency(test_texts)

    print("\nInformation Retrieval:")
    for model in ['climate', 'general']:
        print(f"\n{model.upper()} Model:")
        for metric, val in retrieval[model].items():
            print(f"- {metric}: {val:.4f}")

    print("\nEfficiency:")
    for model in ['climate', 'general']:
        print(f"\n{model.upper()} Model:")
        print(f"- Time: {efficiency[model + '_model']['processing_time']:.2f}s")
        print(f"- Memory: {efficiency[model + '_model']['memory_usage']:.2f}MB")

    print("\nClimate Understanding:")
    for model in ['climate', 'general']:
        sims = understanding[model]['similarities']
        print(f"\n{model.upper()} Model Avg Similarity: {np.mean(sims):.4f}")
        for term in understanding[model]['terms'][:3]:
            print(f"- {term['query']}: {', '.join([f'{t[0]} ({t[1]:.4f})' for t in term['similar_terms']])}")

    session.close()

if __name__ == "__main__":
    main()
