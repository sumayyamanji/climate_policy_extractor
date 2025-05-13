"""
Execution order for the DS205 project pipeline.
This file outlines the sequential steps to process NDC documents and extract 2030 emissions targets.

"""

# Step 1: Crawl the NDC Registry for metadata and PDF links
# → located in: climate-policy-extractor/spiders/ndc_spider.py

# Step 2: Extract text from PDFs
# → python scripts/extract_text.py
# → python scripts/extract_text_worddoc.py  # Optional: For Word docs

# Step 3: Rename and organize PDFs
# → python scripts/rename_pdfs.py

# Step 4: Chunk text and store in PostgreSQL with metadata
# → python scripts/chunk_and_store.py

# Step 5: Train Word2Vec models (lazy vs robust)
# → python scripts/word2vec.py

# Step 6: Visualize and compare Word2Vec clusters
# → python scripts/word2vec_clusters.py

# Step 7: Embed English chunks using ClimateBERT
# → python scripts/cbert.py

# Step 8: Embed English chunks using DistilRoBERTa
# → python scripts/drberta.py

# Step 9: Apply emissions-related tags only (no embedding)
# → python scripts/tag_only.py

# Step 10: Detect 2030 emissions target patterns using regex
# → python scripts/target_patterns.py

# Step 11: Visualize embedding spaces (t-SNE/PCA)
# → python scripts/visualise_embeddings.py

# Step 12: Compare cosine similarity rankings between models
# → python scripts/compare_similarity.py

# Step 13: Evaluate retrieval metrics (embedding diversity, tag recall)
# → python scripts/model_evaluation.py

# Step 14: Run full pipeline evaluation across 5 sample queries
# → python scripts/run_evaluation.py

# Step 15: Compute additional metrics (country diversity, overlap)
# → python scripts/additional_metrics.py

# Step 16: Run extraction pipeline
# → python scripts/run_extraction.py

# Step 17: Run semantic vector search with Word2Vec expansion
# → python scripts/vector_search.py

# Step 18: Find ground truths for vector search
# → python scripts/ground_truth_vs_data.py

# Step 19: Evaluate precision/recall of vector search 
# → python scripts/evaluate_vector_search.py
# e.g. → python scripts/evaluate_vector_search.py --threshold 0.7 --level paragraph

# ---------------------------------------------

# Optional: Utility/debugging scripts (used when needed)
# These can be found in the archive folder

