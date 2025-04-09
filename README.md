# Climate Policy Extractor

## Overview

This project provides a framework for analyzing climate policy information from National Determined Contributions (NDC) documents submitted to the UNFCCC. It is designed as part of the DS205 course at the London School of Economics and Political Science.

The Climate Policy Extractor helps you:

1. **Collect National Determined Contributions (NDC) documents** from the [UNFCCC registry](https://unfccc.int/NDCREG)
2. **Extract and process text** from these documents using NLP techniques
3. **Generate embeddings** for document chunks to enable semantic search
4. **Build an information retrieval system** to extract specific climate policy information, such as emissions reduction targets

This tool aims to assist analysts in quickly finding and extracting relevant climate policy information from lengthy policy documents, making the assessment of climate commitments more efficient and accurate.

## Project Structure

```
climate_policy_extractor/
├── climate_policy_extractor/ # Main package
│ ├── init.py # Package initialization
│ ├── downloaders.py # Downloading logic
│ ├── evaluation.py # Evaluation metrics
│ ├── extraction.py # Policy extraction logic
│ ├── items.py # Item definitions
│ ├── logger_setup.py # Logger configuration
│ ├── models.py # Database models
│ ├── pipelines.py # Data processing pipelines
│ ├── settings.py # Configuration settings
│ ├── utils.py # Utility functions
│ └── spiders/ # Web scraping spiders
├── archive/ # Archived files
│ ├── clear_chunk_insertions.py
│ ├── check_for_evaluating_vector_search.py
│ ├── check_pdfs.py
│ ├── check_schema.py
│ ├── clear_chunks.py
│ ├── export_policy_extractions.py
│ └── read_tags.py
├── data/ # Data directory
│ ├── ndc-docs-lazy/ # Lazy extraction documents
│ ├── nds-docs-robust/ # Robust extraction documents
│ ├── pdfs/ # PDF documents
│ ├── progress/ # Progress tracking files
│ ├── worddocs/ # Word documents
│ ├── ground_truth.json # Ground truth data
│ ├── processed_lazy_tokens.pkl # Lazy extraction tokens
│ ├── processed_robust_tokens.pkl # Robust extraction tokens
│ ├── word2vec_lazy.model # Lazy extraction word2vec model
│ └── word2vec_robust.model # Robust extraction word2vec model
├── exports/ # Exported data
│ └── policy_extractionsbackup.json
├── logs/ # Log files
├── notebooks/ # Jupyter notebooks
├── outputs/ # Evaluation results
│ ├── climate_understanding.json
│ ├── climatebert_similar.png
│ ├── distilrobert_similar.png
│ ├── evaluation_summary.csv
│ ├── f1_paragraph_plot.png
│ ├── lazy_similarlity_matrix.csv
│ ├── lazy_word2vec_clusters.csv
│ ├── lazy_word2vec_clusters.png
│ ├── robust_similarlity_matrix.csv
│ ├── robust_word2vec_clusters.csv
│ ├── robust_word2vec_clusters.png
│ ├── tsne_plot.png
│ ├── w2v_lazy_similarlity.png
│ └── w2v_robust_similarlity.png
├── report/ # Reports and documentation
│ ├── 01_document_analysis.ipynb
│ ├── 02_embedding_and_generation.ipynb
│ └── 03_extraction.ipynb
├── scripts/ # Command-line scripts
│ ├── additional_metrics.py
│ ├── visualise_embeddings.py
│ ├── model_evaluation.py
│ ├── compare_similarity.py
│ ├── run_extraction.py
│ ├── evaluate_vector_search.py
│ ├── ground_truth_vs_data.py
│ ├── vector_search.py
│ ├── word2vec.py
│ ├── word2vec_clusters.py
│ ├── tag_only.py
│ ├── target_patterns.py
│ ├── extract_text.py
│ ├── run_evaluation.py
│ ├── cbert.py
│ ├── chunk_and_store.py
│ ├── drberta.py
│ ├── extract_text_worddoc.py
│ └── rename_pdfs.py
├── venv/ # Virtual environment
├── .env # Environment variables
├── .env.sample # Sample environment variables
├── .gitignore # Git ignore file
├── CONTRIBUTING.md # Contribution guidelines
├── README.md # Project documentation
├── requirements.txt # Python dependencies
├── scrapy.cfg # Scrapy configuration
├── scrapy.log # Scrapy log file
└── tasks.py # Task execution order
```

## Execution Order

The complete execution order and task dependencies can be found in `tasks.py`. This file contains a comprehensive list of all tasks and their dependencies, ensuring the correct sequence of operations.

## Gitignore

The following files and directories have been added to `.gitignore`:

- `climate_policy_extractor/__pycache__/` - Python bytecode cache
- `notebooks/` - Jupyter notebooks
- `logs/` - Log files
- `venv/` - Virtual environment
- `climate_policies.db` - SQLite database
- `scrapy.log` - Scrapy crawler logs
- `data/ndc-docs-lazy/` - Lazy extraction documents
- `data/ndc-docs-robust/` - Robust extraction documents
- `data/pdfs/` - PDF documents
- `data/processed/` - Processed data
- `data/progress/` - Progress tracking files
- `data/worddocs/` - Word documents
- `data/processed_lazy_tokens.pkl` - Lazy extraction tokens
- `data/processed_robust_tokens.pkl` - Robust extraction tokens
- `data/word2vec_lazy.model` - Lazy extraction word2vec model
- `data/word2vec_robust.model` - Robust extraction word2vec model

## Key Features

- **Document Processing**: Automated extraction of text from PDF documents
- **Policy Extraction**: Identification of climate policy targets and commitments
- **Vector Search**: Semantic search capabilities using document embeddings
- **Evaluation Framework**: Comprehensive metrics for assessing extraction quality

## Challenges and Solutions

### 1. Policy Target Identification  
**Challenge**: Accurately identifying and extracting numerical targets from unstructured text.  
**Solution**: Developed a multi-stage extraction process using transformer models and rule-based post-processing to handle various target formats.

### 2. Evaluation Metrics  
**Challenge**: Getting zero values for precision, recall, and F1 scores in initial evaluations.  
**Solution**:  
- Improved ground truth generation to be more inclusive  
- Adjusted vector search parameters for better matching  
- Implemented multiple evaluation levels (document, page, paragraph)

### 3. Text Extraction from PDFs  
**Challenge**: Struggled to extract meaningful text due to noisy sections like acknowledgements, disclaimers, and contents-style pages (even when not explicitly titled "Contents"). These often introduced irrelevant page numbers or fragmented phrases into the chunking process.  
**Solution**:  
- Created custom heuristics to detect and filter out non-content pages based on structure, repetition, and position  
- Tuned the robust extraction pipeline to prioritize dense, semantically rich sections while ignoring layout-based noise

### 4. Transformer Embedding Efficiency  
**Challenge**: Running ClimateBERT and DistilRoBERTa embeddings across thousands of chunks was time-consuming and memory-intensive.  
**Solution**:  
- Introduced **batch processing** to reduce total runtime  
- Used **mean pooling** to efficiently convert token-level embeddings into fixed-size vectors  
- Skipped chunks with very short content (e.g., `<10 characters`) to avoid wasteful computation  
- Ran tag extraction only **after** embeddings were completed to prevent redundant model inference

### 5. Schema Integration for Evaluation  
**Challenge**: Misalignment between fields used by the policy extraction module (for ground truths) and vector search output from ClimateBERT and Word2Vec.  
**Solution**:  
- Standardized identifiers like `paragraph_id` and `target_type` across both systems  
- Refactored evaluation scripts to compare retrieved and extracted data **at the paragraph level**  
- Added safeguards to ensure schema compatibility between components

### 6. Database Schema Evolution  
**Challenge**: Schema changes during development led to missing column errors and compatibility issues.  
**Solution**:  
- Adopted JSONB for flexible metadata storage  
- Used migration scripts to safely evolve schema without data loss  
- Improved error handling and schema version tracking in Git

### 7. Database Performance  
**Challenge**: Query latency increased with a growing number of chunks and documents.  
**Solution**:  
- Implemented chunking strategies to control document granularity  
- Added indexes on frequently queried fields (e.g., `doc_id`, `paragraph_id`)  
- Optimized query filters and limited heavy operations to pre-indexed subsets  
- Leveraged JSONB indexing to maintain flexible yet performant access to metadata


## Future Work

1. **Enhanced Target Extraction**
   - Integrate more advanced NLP models (e.g., span-based extractors or fine-tuned LLMs) for improved accuracy in target identification  
   - Incorporate temporal and conditional logic detection (e.g., targets "by 2035 if funding is available")

2. **User Interface**
   - Build a user-friendly web interface for interactive climate policy search and retrieval  
   - Add visualization tools to compare emissions targets across countries or timeframes  
   - Implement a user feedback system to improve tagging and extraction quality over time

3. **Extended Coverage**
   - Add support for additional document formats such as Word, HTML, or scanned PDFs with OCR  
   - Include historical NDCs and long-form national climate strategies  
   - Expand multilingual support for non-English documents and build a translation pipeline

4. **Database and Infrastructure**
   - Implement robust database migration handling and versioning  
   - Add schema validation and data consistency checks during ingestion  
   - Create optimized indexes tailored to frequent queries (e.g., by country, target year, or keyword)
