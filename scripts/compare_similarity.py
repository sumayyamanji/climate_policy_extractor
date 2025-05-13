# compare_similarity.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from gensim.models import Word2Vec
from transformers import AutoTokenizer, AutoModel
import torch
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define key terms to compare
terms = [
    "emissions", "reduction", "target", "2030", "carbon",
    "climate", "mitigation", "energy", "transport", "net zero"
]

def check_model_files():
    """Check if required model files exist."""
    model_files = {
        "Word2Vec Robust": "data/word2vec_robust.model",
        "Word2Vec Lazy": "data/word2vec_lazy.model"
    }

    missing_files = []
    for name, path in model_files.items():
        if not os.path.exists(path):
            missing_files.append(f"{name} ({path})")

    if missing_files:
        logger.error(f"Missing model files: {', '.join(missing_files)}")
        logger.info("Please run the Word2Vec training scripts first.")
        return False
    return True

def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    try:
        os.makedirs("outputs", exist_ok=True)
        return True
    except Exception as e:
        logger.error(f"Failed to create output directory: {e}")
        return False

def embed_terms_with_transformer(model_name: str, terms: list) -> pd.DataFrame:
    """Embed and compute cosine similarity matrix using HuggingFace transformer model."""
    logger.info(f"Loading transformer model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    embeddings = []
    for term in terms:
        inputs = tokenizer(term, return_tensors="pt", padding=True, truncation=True, max_length=32)
        with torch.no_grad():
            outputs = model(**inputs)
        mean_pooled = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
        embeddings.append(mean_pooled)

    embeddings = np.stack(embeddings)
    sim_matrix = np.inner(embeddings, embeddings)
    return pd.DataFrame(sim_matrix, index=terms, columns=terms)

def build_w2v_matrix(model, terms):
    """Build cosine similarity matrix from Word2Vec model."""
    matrix = pd.DataFrame(index=terms, columns=terms)
    for t1 in terms:
        for t2 in terms:
            try:
                sim = model.wv.similarity(t1, t2)
                matrix.loc[t1, t2] = sim
            except KeyError:
                matrix.loc[t1, t2] = np.nan
    return matrix.astype(float)

def plot_similarity_matrix(matrix, title, filename):
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, cmap="viridis", fmt=".2f", square=True, cbar_kws={'label': 'Cosine Similarity'})
    plt.title(title)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    logger.info(f"✅ Saved: {filename}")

def main():
    if not check_model_files() or not ensure_output_dir():
        return

    try:
        # Load Word2Vec models
        logger.info("Loading Word2Vec models...")
        model_robust = Word2Vec.load("data/word2vec_robust.model")
        model_lazy = Word2Vec.load("data/word2vec_lazy.model")

        # Build W2V similarity matrices
        logger.info("Building Word2Vec similarity matrices...")
        w2v_robust_sim = build_w2v_matrix(model_robust, terms)
        w2v_lazy_sim = build_w2v_matrix(model_lazy, terms)

        # Build transformer similarity matrices
        logger.info("Building transformer similarity matrices...")
        climatebert_sim = embed_terms_with_transformer("climatebert/distilroberta-base-climate-f", terms)
        distilroberta_sim = embed_terms_with_transformer("distilbert-base-uncased", terms)

        # Plot all similarity matrices
        logger.info("Generating plots...")
        plot_similarity_matrix(w2v_robust_sim, "Word2Vec (Robust) Similarity", "outputs/w2v_robust_similarity.png")
        plot_similarity_matrix(w2v_lazy_sim, "Word2Vec (Lazy) Similarity", "outputs/w2v_lazy_similarity.png")
        plot_similarity_matrix(climatebert_sim, "ClimateBERT Similarity", "outputs/climatebert_similarity.png")
        plot_similarity_matrix(distilroberta_sim, "DistilRoBERTa Similarity", "outputs/distilroberta_similarity.png")

        logger.info("✅ All similarity plots generated successfully!")

    except Exception as e:
        logger.error(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
