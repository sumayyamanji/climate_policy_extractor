"""
Word2Vec processing for climate policy documents.
"""
import os
import pickle
from typing import List, Dict, Any
from gensim.models import Word2Vec
from nltk.tokenize import TreebankWordTokenizer
from nltk.stem import WordNetLemmatizer
from gensim.utils import simple_preprocess
import numpy as np
from tqdm import tqdm
from climate_policy_extractor.models import get_db_session, DocChunk, NDCDocumentModel
import re
import math
from sqlalchemy import text



# Initialize tokenizer and lemmatizer
treebank_tokenizer = TreebankWordTokenizer()
lemmatizer = WordNetLemmatizer()

def tokenize_sentence(sentence: str) -> List[str]:
    """Tokenize a sentence using TreebankWordTokenizer."""
    return [token for token in treebank_tokenizer.tokenize(sentence.lower())]

def handle_negations(tokens: List[str]) -> List[str]:
    """Handle negations in tokens."""
    negated_tokens = []
    for token in tokens:
        if token in ['not', "n't", 'no']:
            negated_tokens.append("not_" + token)
        else:
            negated_tokens.append(token)
    return negated_tokens

def handle_hyphenated_words(tokens: List[str]) -> List[str]:
    """Handle hyphenated words in tokens."""
    return [token.replace('-', '_') for token in tokens]

 #def extract_entities(text: str) -> List[Dict[str, Any]]:
     #"""Extract named entities from text."""
    # Still need to ntity extraction logic
     # return []

def chunk_sentence(sentence: str) -> List[str]:
    """Chunk a sentence to extract 2030 emissions reduction targets."""
    chunks = []
    
    # Patterns for target extraction
    patterns = [
        # Percentage targets with year
        r'\d+%\s+reduction\s+by\s+2030',
        r'reduce\s+by\s+\d+%\s+by\s+2030',
        r'\d+%\s+below\s+\d{4}\s+levels\s+by\s+2030',
        
        # Absolute targets with year
        r'reduce\s+to\s+\d+\s+[A-Za-z]+\s+by\s+2030',
        r'emissions\s+of\s+\d+\s+[A-Za-z]+\s+by\s+2030',
        
        # Net-zero/carbon neutral targets
        r'net-zero\s+by\s+2030',
        r'carbon\s+neutral\s+by\s+2030',
        
        # Relative targets
        r'\d+%\s+below\s+BAU\s+by\s+2030',
        r'\d+%\s+reduction\s+compared\s+to\s+BAU\s+by\s+2030'
    ]
    
    # Apply patterns
    for pattern in patterns:
        matches = re.finditer(pattern, sentence.lower())
        for match in matches:
            chunk = match.group().strip()
            if chunk not in chunks:
                chunks.append(chunk)
    
    # If no specific target found, return the whole sentence
    return chunks if chunks else [sentence]

def process_chunk(chunk: str) -> Dict[str, Any]:    
    """Process a single chunk of text."""
    # Tokenize
    tokens = simple_preprocess(chunk)
    
    # Use Treebank tokenizer for more precise tokenization
    tokens = [token for token in treebank_tokenizer.tokenize(chunk.lower())
             if token.isalnum() or token in ['-', "'"]]
    
    # Lemmatize
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    # Handle negations
    negated_tokens = []
    for token in tokens:
        if token in ['not', "n't", 'no']:
            negated_tokens.append("not_" + token)
        else:
            negated_tokens.append(token)
    
    # Handle hyphenated words
    negated_tokens = [token.replace('-', '_') for token in negated_tokens]
    
    # Extract entities and create chunks
    #entities = extract_entities(chunk)
    chunks = chunk_sentence(chunk)
    
    return {
        'tokens': negated_tokens,
        #'entities': entities,
        'chunks': chunks
    }

def save_progress(processed_chunks: List[Dict[str, Any]], batch_num: int, total_batches: int, chunk_type: str = "robust"):
    """Save progress after each batch.
    
    Args:
        processed_chunks: List of processed chunks
        batch_num: Current batch number
        total_batches: Total number of batches
        chunk_type: Type of chunks being processed ("robust" or "lazy")
    """
    # Create progress directory if it doesn't exist
    os.makedirs("data/progress", exist_ok=True)
    
    # Save current batch with appropriate prefix
    batch_file = f"data/progress/{chunk_type}_batch_{batch_num}.pkl"
    print(f"\nSaving batch {batch_num} to {batch_file}")
    with open(batch_file, "wb") as f:
        pickle.dump(processed_chunks, f)
    print(f"Successfully saved {len(processed_chunks)} chunks in batch {batch_num}")

def process_chunks_parallel(chunks: List[Dict[str, Any]], batch_size: int = 1000, chunk_type: str = "robust") -> List[Dict[str, Any]]:
    """Process chunks in parallel with batching."""
    processed_chunks = []
    total_batches = math.ceil(len(chunks) / batch_size)
    database_url = "postgresql://climate:climate@localhost:5433/climate"
    
    print(f"\nProcessing {chunk_type} chunks in {total_batches} batches")
    
    # Create a single session for the entire batch
    session = get_db_session(database_url)
    
    try:
        for batch_num in tqdm(range(total_batches), desc=f"Processing {chunk_type} batches"):
            start_idx = batch_num * batch_size
            end_idx = min((batch_num + 1) * batch_size, len(chunks))
            batch = chunks[start_idx:end_idx]
            
            batch_processed = []  # Store processed chunks for this batch
            
            # Process current batch
            for chunk in tqdm(batch, desc=f"Batch {batch_num + 1}/{total_batches}", leave=False):
                processed = process_chunk(chunk['content'])
                chunk_data = {
                    'id': chunk['id'],
                    'source_file': chunk['source_file'],
                    'processed': processed
                }
                batch_processed.append(chunk_data)
                
                try:
                    db_chunk = session.query(DocChunk).filter_by(id=chunk['id']).first()
                    if db_chunk:
                        # Store processed data in the processed_data JSONB column
                        db_chunk.processed_data = {
                            'tokens': processed['tokens'],
                            'chunks': processed['chunks']
                        }
                except Exception as e:
                    print(f"Error processing chunk {chunk['id']}: {e}")
            
            # Commit after each batch
            try:
                session.commit()
            except Exception as e:
                session.rollback()
                print(f"Error committing batch {batch_num}: {e}")
            
            # Save progress after each batch using the save_progress function
            save_progress(batch_processed, batch_num, total_batches, chunk_type)
            processed_chunks.extend(batch_processed)
    
    finally:
        # Always close the session
        session.close()
    
    return processed_chunks

def get_single_document_chunks(doc_id: str = "united_states_of_america_english_20241201"):
    """Get sentence chunks for a single document."""
    database_url = "postgresql://climate:climate@localhost:5433/climate"
    session = get_db_session(database_url)
    
    # First, check if the document exists
    doc = session.query(NDCDocumentModel).filter_by(doc_id=doc_id).first()
    if not doc:
        print(f"\nDocument {doc_id} not found in database!")
        session.close()
        return [], []
    
    # Print document info
    print(f"\nDocument found: {doc.doc_id}")
    print(f"Country: {doc.country}")
    print(f"Language: {doc.language}")
    
    # Get all chunks and print their source files
    all_chunks = session.query(DocChunk).filter_by(doc_id=doc_id).all()
    print(f"\nFound {len(all_chunks)} total chunks")
    
    # Count chunks by source file type
    source_file_counts = {}
    for chunk in all_chunks:
        if chunk.source_file:
            source_file_counts[chunk.source_file] = source_file_counts.get(chunk.source_file, 0) + 1
    
    print("\nChunks by source file:")
    for source_file, count in source_file_counts.items():
        print(f"- {source_file}: {count} chunks")
    
    # Split into robust and lazy chunks
    robust_chunks = []
    lazy_chunks = []
    
    for chunk in all_chunks:
        if chunk.content:
            chunk_data = {
                'id': chunk.id,
                'content': chunk.content,
                'source_file': chunk.source_file
            }
            if chunk.source_file and 'robust' in chunk.source_file.lower():
                robust_chunks.append(chunk_data)
            else:
                lazy_chunks.append(chunk_data)
    
    print(f"\nProcessed chunks:")
    print(f"- Robust chunks: {len(robust_chunks)}")
    print(f"- Lazy chunks: {len(lazy_chunks)}")
    
    session.close()
    return robust_chunks, lazy_chunks

def get_sentence_chunks():
    """Get only English sentence chunks from the database."""
    database_url = "postgresql://climate:climate@localhost:5433/climate"
    session = get_db_session(database_url)
    chunks = session.query(DocChunk).all()
    session.close()

    robust_chunks = []
    lazy_chunks = []

    for chunk in chunks:
        if chunk.content:
            lang = chunk.chunk_metadata.get("language", "en")
            if lang != "en":
                continue  # 🛑 Skip non-English chunks

            chunk_data = {
                "id": chunk.id,
                "content": chunk.content,
                "source_file": chunk.source_file
            }

            if chunk.source_file and "robust" in chunk.source_file.lower():
                robust_chunks.append(chunk_data)
            else:
                lazy_chunks.append(chunk_data)


    return robust_chunks, lazy_chunks



def main():
    # Note: You can safely re-run this script on the US document multiple times.
    # Each run will overwrite the previous results in data/processed_*_tokens.pkl
    # print("Starting word2vec processing for single document...")
    
    # # Get chunks for single document
    # doc_id = "united_states_of_america_english_20241201"
    # robust_chunks, lazy_chunks = get_single_document_chunks(doc_id)
    
    # if not robust_chunks and not lazy_chunks:
    #     print(f"No sentences found to process for document {doc_id}!")
    #     return
    
    # print(f"\nFound {len(robust_chunks)} robust chunks and {len(lazy_chunks)} lazy chunks")
    
    # # Process robust chunks in batches
    # if robust_chunks:
    #     print("\nProcessing robust chunks...")
    #     robust_processed = process_chunks_parallel(robust_chunks, batch_size=100, chunk_type="robust")
    #     print(f"Processed {len(robust_processed)} robust chunks")
    
    # # Process lazy chunks in batches
    # if lazy_chunks:
    #     print("\nProcessing lazy chunks...")
    #     lazy_processed = process_chunks_parallel(lazy_chunks, batch_size=100, chunk_type="lazy")
    #     print(f"Processed {len(lazy_processed)} lazy chunks")

    # Process all documents
    print("\nProcessing all documents...")
    robust_chunks, lazy_chunks = get_sentence_chunks()
    
    if not robust_chunks and not lazy_chunks:
        print("No sentences found to process!")
        return
    
    # Process robust chunks in batches
    if robust_chunks:
        print("\nProcessing robust chunks...")
        robust_processed = process_chunks_parallel(robust_chunks, chunk_type="robust")
        print(f"Processed {len(robust_processed)} robust chunks")
    
    # Process lazy chunks in batches
    if lazy_chunks:
        print("\nProcessing lazy chunks...")
        lazy_processed = process_chunks_parallel(lazy_chunks, chunk_type="lazy")
        print(f"Processed {len(lazy_processed)} lazy chunks")
    

if __name__ == "__main__":
    main()

