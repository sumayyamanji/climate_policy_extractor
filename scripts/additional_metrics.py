import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
database_url = os.getenv("DATABASE_URL")
engine = create_engine(database_url)

# ---------------------------------------------
# Utilities
# ---------------------------------------------

def load_embeddings(tag="net_zero", limit=100):
    """Load ClimateBERT, DRBERTa, and Word2Vec embeddings for chunks with a specific tag"""
    with engine.connect() as conn:
        query = text(f"""
            SELECT id, content, climatebert_embedding, distilroberta_embedding
            FROM document_chunks
            WHERE chunk_metadata->'emissions_target_tags' @> :tag_json
              AND climatebert_embedding IS NOT NULL
              AND distilroberta_embedding IS NOT NULL
            LIMIT :limit
        """)
        rows = conn.execute(query, {
            "tag_json": json.dumps([tag]),
            "limit": limit
        }).fetchall()

    if not rows:
        print(f"No chunks found with tag '{tag}' and embeddings.")
        return None, None

    climatebert_vecs = []
    drberta_vecs = []

    for row in rows:
        climatebert_vecs.append(np.array(json.loads(row.climatebert_embedding)))
        drberta_vecs.append(np.array(json.loads(row.distilroberta_embedding)))

    return (
        np.array(climatebert_vecs),
        np.array(drberta_vecs)
    )

def get_embedding_stats(sim_matrix, method_name):
    max_similarity = np.max(sim_matrix)
    min_similarity = np.min(sim_matrix)
    range_similarity = max_similarity - min_similarity
    mean_similarity = np.mean(sim_matrix)
    std_similarity = np.std(sim_matrix)

    stats = {
        'max_similarity': max_similarity,
        'min_similarity': min_similarity,
        'range_similarity': range_similarity,
        'mean_similarity': mean_similarity,
        'std_similarity': std_similarity,
        'sparsity': np.sum(sim_matrix < 0.1) / sim_matrix.size,
        'density': np.sum(sim_matrix > 0.9) / sim_matrix.size,
    }

    return stats

def compare_embedding_spaces(embedding_dict):
    results = {}
    scaler = StandardScaler()

    for name, vecs in embedding_dict.items():
        scaled = scaler.fit_transform(vecs)
        results[name] = {
            'dimensionality': scaled.shape[1],
            'mean_magnitude': np.mean(np.linalg.norm(scaled, axis=1)),
            'std_magnitude': np.std(np.linalg.norm(scaled, axis=1)),
            'mean_variance': np.mean(np.var(scaled, axis=0))
        }

    return results

def analyze_embeddings():
    cb, dr = load_embeddings(tag="net_zero", limit=100)
    if cb is None:
        return

    embeddings = {
        'ClimateBERT': cb,
        'DRBERTa': dr
    }

    similarity_stats = {
        name: get_embedding_stats(np.corrcoef(vecs), name)
        for name, vecs in embeddings.items()
    }

    space_stats = compare_embedding_spaces(embeddings)

    print("\n=== Similarity Statistics ===")
    for model, stats in similarity_stats.items():
        print(f"\n{model}:")
        for k, v in stats.items():
            print(f"- {k}: {v:.4f}")

    print("\n=== Embedding Space Stats ===")
    for model, stats in space_stats.items():
        print(f"\n{model}:")
        for k, v in stats.items():
            print(f"- {k}: {v:.4f}")

    print(pd.describe_option())

if __name__ == "__main__":
    analyze_embeddings()
