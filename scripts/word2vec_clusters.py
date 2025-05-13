import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

# === Define semantic categories ===
CATEGORIES = {
    'emissions': ['emissions', 'carbon', 'co2', 'greenhouse', 'pollution'],
    'reduction': ['reduction', 'mitigation', 'cutting', 'decrease'],
    'targets': ['target', 'goal', 'commitment', 'net zero', '2030'],
    'energy': ['renewable', 'fossil', 'clean', 'power', 'electricity'],
    'transport': ['transport', 'mobility', 'vehicle', 'public', 'electric'],
    'agriculture': ['farming', 'agriculture', 'land use', 'sustainable'],
    'waste': ['recycling', 'waste', 'disposal'],
    'industry': ['industry', 'manufacturing', 'production'],
    'economy': ['gdp', 'economy', 'national'],
    'intensity': ['intensity', 'efficiency', 'ratio'],
}

# === Load Word2Vec model ===
def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    return Word2Vec.load(model_path)

# === Extract term vectors ===
def extract_vectors(model, categories):
    rows = []
    missing = []
    for cat, terms in categories.items():
        for term in terms:
            if term in model.wv:
                rows.append((term, cat, model.wv[term]))
            else:
                missing.append(term)
                print(f"[!] Term not found in vocab: {term}")
    df = pd.DataFrame(rows, columns=["term", "category", "vector"])
    return df, missing

# === Reduce to 2D for plotting ===
def reduce_dimensions(df, method="tsne"):
    X = np.vstack(df["vector"].values)
    reducer = TSNE(n_components=2, random_state=42) if method == "tsne" else PCA(n_components=2)
    X_red = reducer.fit_transform(X)
    df[["x", "y"]] = X_red
    return df

# === Plot word clusters ===
def plot_clusters(df, title, save_path=None):
    plt.figure(figsize=(10, 8))
    for cat in df["category"].unique():
        subset = df[df["category"] == cat]
        plt.scatter(subset["x"], subset["y"], label=cat)
        for _, row in subset.iterrows():
            plt.text(row["x"], row["y"], row["term"], fontsize=8)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"💾 Saved plot to: {save_path}")
    else:
        plt.show()
    
    plt.close()

# === Save clustered terms to CSV ===
def save_to_csv(df, path):
    export = df.drop(columns=["vector", "x", "y"])
    export.to_csv(path, index=False)
    print(f"💾 Saved: {path}")

# === Analyze similarity matrix ===
def analyze_similarity_matrix(model_robust, model_lazy):
    terms = sorted({t for term_list in CATEGORIES.values() for t in term_list if ' ' not in term_list})
    matrix_robust = pd.DataFrame(index=terms, columns=terms)
    matrix_lazy = pd.DataFrame(index=terms, columns=terms)

    for t1 in terms:
        for t2 in terms:
            if t1 == t2:
                matrix_robust.loc[t1, t2] = 1.0
                matrix_lazy.loc[t1, t2] = 1.0
                continue
            try:
                matrix_robust.loc[t1, t2] = model_robust.wv.similarity(t1, t2)
            except KeyError:
                matrix_robust.loc[t1, t2] = np.nan
            try:
                matrix_lazy.loc[t1, t2] = model_lazy.wv.similarity(t1, t2)
            except KeyError:
                matrix_lazy.loc[t1, t2] = np.nan

    # Summary stats
    robust_vals = matrix_robust.values.flatten()
    lazy_vals = matrix_lazy.values.flatten()
    robust_vals = robust_vals[~np.isnan(robust_vals) & (robust_vals < 1.0)]
    lazy_vals = lazy_vals[~np.isnan(lazy_vals) & (lazy_vals < 1.0)]

    print("\n📊 Robust Similarity Summary:")
    print(f"Mean: {np.mean(robust_vals):.4f}, Std: {np.std(robust_vals):.4f}")

    print("\n📊 Lazy Similarity Summary:")
    print(f"Mean: {np.mean(lazy_vals):.4f}, Std: {np.std(lazy_vals):.4f}")

    print("\n🧾 Sample (Robust):")
    print(matrix_robust.iloc[:5, :5])

    print("\n🧾 Sample (Lazy):")
    print(matrix_lazy.iloc[:5, :5])

    return matrix_robust, matrix_lazy

# === Run all steps ===
def run_word2vec_cluster_analysis():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(root, "data")
    output_path = os.path.join(root, "outputs")
    os.makedirs(output_path, exist_ok=True)

    # Load models
    try:
        model_robust = load_model(os.path.join(data_path, "word2vec_robust.model"))
        print("✅ Loaded robust model")
    except Exception as e:
        print(f"❌ Robust model load failed: {e}")
        return
        
    try:
        model_lazy = load_model(os.path.join(data_path, "word2vec_lazy.model"))
        print("✅ Loaded lazy model")
    except Exception as e:
        print(f"❌ Lazy model load failed: {e}")
        return

    # Extract + reduce
    df_robust, missing_robust = extract_vectors(model_robust, CATEGORIES)
    df_lazy, missing_lazy = extract_vectors(model_lazy, CATEGORIES)

    print(f"\n📉 Missing robust terms: {len(missing_robust)} → {missing_robust}")
    print(f"📉 Missing lazy terms: {len(missing_lazy)} → {missing_lazy}")

    try:
        df_robust = reduce_dimensions(df_robust)
        plot_clusters(df_robust, "Robust Word2Vec Clusters", os.path.join(output_path, "robust_word2vec_clusters.png"))
        save_to_csv(df_robust, os.path.join(output_path, "robust_word2vec_clusters.csv"))
    except Exception as e:
        print(f"⚠️ Could not process robust vectors: {e}")

    try:
        df_lazy = reduce_dimensions(df_lazy)
        plot_clusters(df_lazy, "Lazy Word2Vec Clusters", os.path.join(output_path, "lazy_word2vec_clusters.png"))
        save_to_csv(df_lazy, os.path.join(output_path, "lazy_word2vec_clusters.csv"))
    except Exception as e:
        print(f"⚠️ Could not process lazy vectors: {e}")

    # Similarity matrix comparison
    try:
        matrix_robust, matrix_lazy = analyze_similarity_matrix(model_robust, model_lazy)
        matrix_robust.to_csv(os.path.join(output_path, "robust_similarity_matrix.csv"))
        matrix_lazy.to_csv(os.path.join(output_path, "lazy_similarity_matrix.csv"))
        print("💾 Saved similarity matrices")
    except Exception as e:
        print(f"❌ Similarity matrix comparison failed: {e}")

    print("\n✅ Word2Vec cluster analysis complete.")
    print(f"📂 Results saved in: {output_path}")

if __name__ == "__main__":
    run_word2vec_cluster_analysis()
