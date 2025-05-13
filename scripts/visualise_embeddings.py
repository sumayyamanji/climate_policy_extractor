import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from tqdm import tqdm
from target_patterns import find_target_patterns, match_target_patterns
import re

# Load DB URL
load_dotenv()
database_url = os.getenv("DATABASE_URL")
engine = create_engine(database_url)

# Load patterns for tagging
patterns = find_target_patterns()

def check_database_state():
    """Check available tags and embedding counts in the database."""
    with engine.connect() as conn:
        # Check available tags
        tags_result = conn.execute(text("""
            SELECT DISTINCT jsonb_array_elements_text(chunk_metadata->'emissions_target_tags') as tag
            FROM document_chunks
            WHERE chunk_metadata->'emissions_target_tags' IS NOT NULL
        """))
        available_tags = [row[0] for row in tags_result.fetchall()]
        print("\nAvailable tags:")
        for tag in available_tags:
            print(f"- {tag}")

        # Check embedding counts
        embedding_counts = conn.execute(text("""
            SELECT 
                COUNT(*) as total_chunks,
                COUNT(CASE WHEN climatebert_embedding IS NOT NULL THEN 1 END) as climatebert_count,
                COUNT(CASE WHEN distilroberta_embedding IS NOT NULL THEN 1 END) as distilroberta_count,
                COUNT(CASE WHEN climatebert_embedding IS NOT NULL AND distilroberta_embedding IS NOT NULL THEN 1 END) as both_count
            FROM document_chunks
        """))
        counts = embedding_counts.fetchone()
        print("\nEmbedding counts:")
        print(f"Total chunks: {counts[0]}")
        print(f"Chunks with ClimateBERT embeddings: {counts[1]}")
        print(f"Chunks with DistilRoBERTa embeddings: {counts[2]}")
        print(f"Chunks with both embeddings: {counts[3]}")

# t-SNE visualization function
def visualize_tsne_by_tag(tag="net_zero", sample_size=5000, perplexity=30, save_path="outputs/tsne_plot.png"):
    # First check database state
    check_database_state()

    # Get chunks with both embeddings
    query = text("""
        SELECT id, content, chunk_metadata,
               climatebert_embedding, distilroberta_embedding
        FROM document_chunks
        WHERE climatebert_embedding IS NOT NULL
          AND distilroberta_embedding IS NOT NULL
          AND chunk_metadata->>'language' = 'en'
        LIMIT :limit
    """)

    with engine.connect() as conn:
        rows = conn.execute(query, {
            "limit": sample_size
        }).fetchall()

    if not rows:
        print(f"\nNo chunks found with both embeddings.")
        return

    # Add tags to chunks that match the pattern
    tagged_chunks = []
    print("\nDebug: Checking chunks for net_zero patterns...")
    print(f"Total chunks to check: {len(rows)}")
    
    # Count potential matches
    potential_matches = 0
    
    for row in rows:
        content = row.content.lower()
        tags = match_target_patterns(content, patterns)
        
        # Check for keywords that might indicate net-zero content
        has_net = "net" in content
        has_zero = "zero" in content
        has_carbon = "carbon" in content
        has_neutral = "neutral" in content
        
        if tag in tags:
            tagged_chunks.append(row)
            print(f"\nFound matching chunk:")
            print(f"ID: {row.id}")
            print(f"Content: {row.content[:300]}...")  # Show more content
            print(f"Tags: {tags}")
            print(f"Matching patterns:")
            for p in patterns[tag]:
                if re.search(p, content, re.IGNORECASE):
                    print(f"✅ {p}")
        elif (has_net and has_zero) or (has_carbon and has_neutral):
            potential_matches += 1
            # Print potential matches for debugging
            print(f"\nPotential match (contains relevant keywords):")
            print(f"ID: {row.id}")
            print(f"Content: {row.content[:300]}...")  # Show more content
            print(f"Keywords found: net={has_net}, zero={has_zero}, carbon={has_carbon}, neutral={has_neutral}")
            # Only show patterns that almost match
            close_patterns = []
            for p in patterns[tag]:
                if any(term in p for term in ['carbon neutral', 'net zero']):
                    close_patterns.append(p)
            print(f"Similar patterns to check:")
            for p in close_patterns[:3]:  # Show only first 3 similar patterns
                print(f"- {p}")
    
    print(f"\nSummary:")
    print(f"Total chunks checked: {len(rows)}")
    print(f"Chunks with potential net-zero content: {potential_matches}")
    print(f"Chunks that matched patterns: {len(tagged_chunks)}")

    if not tagged_chunks:
        print(f"\nNo chunks found with tag '{tag}'.")
        # Print some example chunks to help debug
        print("\nDebug: Showing some example chunks that didn't match:")
        for i, row in enumerate(rows[:5]):  # Show first 5 chunks
            print(f"\nExample chunk {i+1}:")
            print(f"ID: {row.id}")
            print(f"Content: {row.content[:200]}...")
            print(f"Tags found: {match_target_patterns(row.content, patterns)}")
        return

    print(f"\nFound {len(tagged_chunks)} chunks with tag '{tag}'")

    climate_embeddings = []
    drb_embeddings = []
    labels = []
    model_types = []

    for row in tagged_chunks:
        try:
            climate_vec = np.array(json.loads(row.climatebert_embedding))
            drb_vec = np.array(json.loads(row.distilroberta_embedding))
            if len(climate_vec) == 768 and len(drb_vec) == 768:
                climate_embeddings.append(climate_vec)
                drb_embeddings.append(drb_vec)
                labels.append(f"Chunk {row.id}")
                model_types.append('ClimateBERT')
                model_types.append('DistilRoBERTa')
        except Exception as e:
            print(f"Error loading vector for chunk {row.id}: {e}")

    if not climate_embeddings or not drb_embeddings:
        print("No valid embeddings found for visualization")
        return

    # Convert lists to numpy arrays
    climate_embeddings = np.array(climate_embeddings)
    drb_embeddings = np.array(drb_embeddings)
    
    combined = np.vstack([climate_embeddings, drb_embeddings])

    print(f"Running t-SNE on {len(combined)} vectors...")
    tsne = TSNE(n_components=2, perplexity=min(30, len(combined)-1), random_state=42, n_iter=1000)
    reduced = tsne.fit_transform(combined)

    x = reduced[:, 0]
    y = reduced[:, 1]

    # Plot
    plt.figure(figsize=(10, 8))
    
    # Split the data for the two models
    n_climate = len(climate_embeddings)
    
    # Plot ClimateBERT points
    plt.scatter(x[:n_climate], y[:n_climate], 
               label="ClimateBERT",
               alpha=0.7,
               c="blue",
               marker='o')
               
    # Plot DistilRoBERTa points
    plt.scatter(x[n_climate:], y[n_climate:],
               label="DistilRoBERTa",
               alpha=0.7,
               c="orange",
               marker='s')

    plt.title(f"t-SNE Visualization of Embeddings for tag: '{tag}'")
    plt.xlabel("t-SNE Dim 1")
    plt.ylabel("t-SNE Dim 2")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"✅ t-SNE plot saved to {save_path}")

if __name__ == "__main__":
    visualize_tsne_by_tag(tag="net_zero", sample_size=5000)
