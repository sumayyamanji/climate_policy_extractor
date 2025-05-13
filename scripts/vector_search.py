from typing import List, Dict, Optional
import os
import sys
import glob
import numpy as np
from sqlalchemy import text
from sentence_transformers import SentenceTransformer
from gensim.models import Word2Vec
from climate_policy_extractor.models import DocChunk, NDCDocumentModel, get_db_session
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import json

class VectorSearch:
    def __init__(self, model_type='climatebert', model_name='climatebert/distilroberta-base-climate-f',
                 word2vec_path='data/word2vec_robust.model', 
                 batch_size=20, num_workers=None, session=None):
        self.session = session
        self.model_type = model_type
        self.batch_size = batch_size
        self.num_workers = num_workers or max(1, cpu_count() - 1)
        self.model = SentenceTransformer(model_name)

        # Load robust Word2Vec model
        try:
            self.word2vec_model = Word2Vec.load(word2vec_path)
            print(f"✅ Loaded robust Word2Vec model from {word2vec_path}")
        except Exception as e:
            self.word2vec_model = None
            print(f"⚠️ Robust Word2Vec model not found: {e}")

        # Fallback terms if Word2Vec model is not available
        self.target_terms = {
            'emissions': ['ghg', 'carbon', 'pollution'],
            'reduction': ['cutting', 'mitigation'],
            'net zero': ['climate neutral', 'zero emissions'],
            'energy': ['power', 'electricity', 'generation'],
            'transport': ['mobility', 'vehicles', 'transit'],
            'climate': ['environmental', 'global warming', 'temperature'],
            'finance': ['funding', 'investment', 'financial'],
            'target': ['goal', 'objective', 'commitment'],
            '2030': ['2025', '2020', '2035', 'mid-century'],
            'renewable': ['clean', 'sustainable', 'green']
        }
        
        # Load common climate terms for embedding-based expansion
        self.climate_terms = [
            "emissions", "reduction", "target", "climate", "energy", 
            "renewable", "transport", "finance", "adaptation", "mitigation",
            "carbon", "greenhouse", "sustainable", "clean", "electric",
            "2030", "net zero", "zero emissions", "climate neutral"
        ]
        
        # Pre-compute embeddings for climate terms
        self.climate_term_embeddings = {}
        try:
            for term in self.climate_terms:
                self.climate_term_embeddings[term] = self.model.encode(term)
            print(f"✅ Pre-computed embeddings for {len(self.climate_terms)} climate terms")
        except Exception as e:
            print(f"⚠️ Error pre-computing climate term embeddings: {e}")

    def get_similar_terms(self, term: str) -> List[str]:
        """Get similar terms using the robust Word2Vec model."""
        if self.word2vec_model is None:
            return self.target_terms.get(term.lower(), [])
            
        try:
            similar = self.word2vec_model.wv.most_similar(term, topn=5)
            return [word for word, _ in similar]
        except KeyError:
            return self.target_terms.get(term.lower(), [])
            
    def get_similar_terms_from_embeddings(self, term: str, top_k: int = 3) -> List[str]:
        """Find similar terms using pre-computed ClimateBERT embeddings."""
        if not self.climate_term_embeddings:
            return []
            
        try:
            # Encode the query term
            query_embedding = self.model.encode(term)
            
            # Calculate similarities with all climate terms
            similarities = {}
            for climate_term, climate_embedding in self.climate_term_embeddings.items():
                if climate_term.lower() != term.lower():  # Skip the term itself
                    try:
                        similarity = self._cosine_similarity(query_embedding, climate_embedding)
                        # Check if similarity is a valid number
                        if not np.isnan(similarity) and not np.isinf(similarity):
                            similarities[climate_term] = similarity
                    except Exception as e:
                        print(f"⚠️ Error calculating similarity for term '{climate_term}': {e}")
                        continue
            
            # Sort by similarity and return top_k
            if similarities:
                sorted_terms = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
                return [term for term, _ in sorted_terms[:top_k]]
            else:
                return []
        except Exception as e:
            print(f"⚠️ Error finding similar terms from embeddings: {e}")
            return []

    def search(self, query: str, threshold: float = 0.5, top_k: int = 5,
               filters: Optional[Dict] = None, embedding_column: str = 'climatebert_embedding',
               expand_with_w2v: bool = False, expand_with_embeddings: bool = False) -> List[Dict]:
        """
        Search for document chunks similar to the query.
        
        Args:
            query: The search query
            threshold: Minimum similarity score (0.0 to 1.0)
            top_k: Maximum number of results to return
            filters: Optional filters for the search
            embedding_column: Column name for embeddings
            expand_with_w2v: Whether to expand query with Word2Vec
            expand_with_embeddings: Whether to expand query with ClimateBERT embeddings
            
        Returns:
            List of dictionaries containing search results
        """
        # Start with the original query
        expanded_queries = [query]
        
        # Expand with Word2Vec if requested
        if expand_with_w2v and self.word2vec_model:
            # Get base terms from query
            base_terms = query.lower().split()
            
            # Get similar terms from robust Word2Vec model
            for term in base_terms:
                try:
                    similar_terms = self.word2vec_model.wv.most_similar(term, topn=3)
                    for similar_term, score in similar_terms:
                        if score > 0.5:  # Only add terms with similarity > 0.5
                            expanded_queries.append(similar_term)
                except KeyError:
                    # Term not in vocabulary, skip
                    continue
        
        # Expand with ClimateBERT embeddings if requested
        if expand_with_embeddings:
            # Get base terms from query
            base_terms = query.lower().split()
            
            # Find similar terms using embeddings
            for term in base_terms:
                similar_terms = self.get_similar_terms_from_embeddings(term, top_k=3)
                expanded_queries.extend(similar_terms)
        
        # Remove duplicates while preserving order
        expanded_queries = list(dict.fromkeys(expanded_queries))
        
        # Get embeddings for all queries
        query_embeddings = []
        for q in expanded_queries:
            try:
                embedding = self.model.encode(q)
                query_embeddings.append((q, embedding))
            except Exception as e:
                print(f"Error encoding query '{q}': {e}")
        
        if not query_embeddings:
            print("No valid query embeddings could be generated")
            return []
        
        # Build SQL query
        sql = f"""
            SELECT 
                dc.id, 
                dc.doc_id, 
                dc.content, 
                dc.page_number,
                dc.paragraph_number,
                d.country,
                d.title,
                dc.{embedding_column}
            FROM document_chunks dc
            JOIN documents d ON dc.doc_id = d.doc_id
            WHERE dc.{embedding_column} IS NOT NULL
        """
        
        # Add filters if provided
        params = {}
        if filters:
            if 'country' in filters:
                sql += " AND d.country = :country"
                params['country'] = filters['country']
            if 'doc_id' in filters:
                sql += " AND dc.doc_id = :doc_id"
                params['doc_id'] = filters['doc_id']
        
        # Execute query
        results = self.session.execute(text(sql), params).fetchall()
        
        # Calculate similarities and filter results
        all_results = []
        for row in results:
            # Get embedding from row
            chunk_embedding_str = getattr(row, embedding_column)
            
            # Parse the embedding if it's a string
            try:
                if isinstance(chunk_embedding_str, str):
                    chunk_embedding = json.loads(chunk_embedding_str)
                else:
                    chunk_embedding = chunk_embedding_str
                
                # Convert to numpy array if it's a list
                if isinstance(chunk_embedding, list):
                    chunk_embedding = np.array(chunk_embedding)
                
                # Calculate max similarity across all query embeddings
                max_similarity = 0
                best_query = query
                
                for q, q_embedding in query_embeddings:
                    similarity = self._cosine_similarity(q_embedding, chunk_embedding)
                    if similarity > max_similarity:
                        max_similarity = similarity
                        best_query = q
                
                # Only include results above threshold
                if max_similarity >= threshold:
                    all_results.append({
                        'chunk_id': row.id,
                        'doc_id': row.doc_id,
                        'content': row.content,
                        'page_number': row.page_number,
                        'paragraph_number': row.paragraph_number,
                        'country': row.country,
                        'title': row.title,
                        'similarity': max_similarity,
                        'query_used': best_query
                    })
            except Exception as e:
                print(f"Error processing embedding for chunk {row.id}: {e}")
                continue
        
        # Sort by similarity
        all_results.sort(key=lambda x: x['similarity'], reverse=True)
        
        # Apply country diversity filtering
        diverse_results = []
        countries_seen = set()
        
        for result in all_results:
            country = result['country']
            
            # If we've already seen this country, skip unless we have fewer results than top_k
            if country in countries_seen and len(diverse_results) >= top_k:
                continue
                
            diverse_results.append(result)
            countries_seen.add(country)
            
            # If we have enough diverse results, stop
            if len(diverse_results) >= top_k:
                break
        
        return diverse_results

    def _cosine_similarity(self, vec1, vec2):
        """Calculate cosine similarity between two vectors."""
        # Convert to numpy arrays if they aren't already
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        # Calculate dot product
        dot_product = np.dot(vec1, vec2)
        
        # Calculate norms
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        # Avoid division by zero
        if norm1 == 0 or norm2 == 0:
            return 0
            
        # Calculate cosine similarity
        return dot_product / (norm1 * norm2)

    def test_embeddings(self, num_files: int = 4):
        lazy_files = sorted(glob.glob("data/ndc-docs-lazy/*.txt"))[:num_files]
        robust_files = sorted(glob.glob("data/ndc-docs-robust/*.txt"))[:num_files]

        print("Testing embedding generation...")
        for f in lazy_files + robust_files:
            print(f"- {f}")

    def __del__(self):
        if self.session:
            self.session.close()

def main():
    """Run a demonstration of the vector search functionality."""
    print("🔍 Vector Search Demo")
    print("=" * 50)
    
    # Connect to the database
    database_url = os.getenv("DATABASE_URL", "postgresql://climate:climate@localhost:5433/climate")
    session = get_db_session(database_url)
    
    # Check if there are any documents with embeddings
    print("\n🔍 Checking database for documents with embeddings...")
    count_query = """
        SELECT COUNT(*) 
        FROM document_chunks 
        WHERE climatebert_embedding IS NOT NULL
    """
    count = session.execute(text(count_query)).scalar()
    print(f"Found {count} document chunks with ClimateBERT embeddings")
    
    if count == 0:
        print("⚠️ No documents with ClimateBERT embeddings found in the database.")
        print("You may need to generate embeddings for your documents first.")
        session.close()
        return
    
    # Check the structure of the embeddings
    print("\n🔍 Checking embedding structure...")
    sample_query = """
        SELECT climatebert_embedding 
        FROM document_chunks 
        WHERE climatebert_embedding IS NOT NULL 
        LIMIT 1
    """
    sample = session.execute(text(sample_query)).scalar()
    if sample:
        print(f"Embedding type: {type(sample)}")
        if isinstance(sample, dict):
            print(f"Embedding keys: {list(sample.keys())}")
        elif isinstance(sample, list):
            print(f"Embedding length: {len(sample)}")
    else:
        print("Could not retrieve a sample embedding")
    
    # Initialize the vector search
    vector_search = VectorSearch(session=session)
    
    # Example queries
    queries = [
        "emissions reduction target by 2030",
        "renewable energy goals",
        "climate finance commitments"
    ]
    
    print("\n📝 Running example searches with improved diversity and expansion:")
    for query in queries:
        print(f"\n🔎 Query: '{query}'")
        # Use higher threshold and enable both types of query expansion
        results = vector_search.search(
            query, 
            threshold=0.5,  # Increased from 0.3 to 0.5
            top_k=5, 
            embedding_column='climatebert_embedding',
            expand_with_w2v=True,  # Enable Word2Vec expansion
            expand_with_embeddings=True  # Enable ClimateBERT expansion
        )
        
        if not results:
            print("   No results found.")
            continue
            
        for i, result in enumerate(results, 1):
            print(f"\n   Result {i}:")
            print(f"   - Country: {result['country']}")
            print(f"   - Title: {result['title']}")
            print(f"   - Page: {result['page_number']}")
            print(f"   - Paragraph: {result['paragraph_number']}")
            print(f"   - Similarity: {result['similarity']:.4f}")
            print(f"   - Query used: {result['query_used']}")
            print(f"   - Content: {result['content'][:1000]}...")  # Increased from 500 to 1000 characters
    
    session.close()
    print("\n✅ Vector search demo completed.")

if __name__ == "__main__":
    main()
