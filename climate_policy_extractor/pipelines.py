"""
Item pipelines for the climate policy extractor.
"""
import os
from datetime import datetime, date
from dotenv import load_dotenv
from itemadapter import ItemAdapter
from urllib.parse import unquote

from scrapy.exceptions import DropItem
from scrapy.utils.project import get_project_settings

from climate_policy_extractor.models import NDCDocumentModel, DocChunk, init_db, get_db_session
from .utils import now_london_time
from scripts.chunk_and_store import chunk_and_store_worddoc
from climate_policy_extractor.logger_setup import get_logger

# Import preprocessing functions from word2vec.py script
from scripts.word2vec import (
    tokenize_sentence, 
    handle_negations,
    remove_rare_words, 
    extract_entities,
    handle_hyphenated_words,
    chunk_sentence
)

# Import PDF extraction functions
from scripts.extract_text import extract_text_lazy, extract_text_robust

from gensim.models import Word2Vec
import numpy as np

def generate_doc_id(item):
    """Generate a document ID from item metadata."""
    country = item.get('country', 'unknown').lower().replace(" ", "_")
    lang = item.get('language', 'unknown').lower().replace(" ", "_")
    try:
        # Ensure we're using just the date part for the ID
        submission_date = item.get('submission_date')
        if isinstance(submission_date, datetime):
            date_str = submission_date.date().strftime('%Y%m%d')
        elif isinstance(submission_date, date):
            date_str = submission_date.strftime('%Y%m%d')
        else:
            date_str = 'unknown_date'
    except:
        date_str = 'unknown_date'
    
    return f"{country}_{lang}_{date_str}"

class PostgreSQLPipeline:
    """Pipeline for storing NDC documents in PostgreSQL."""

    def __init__(self, db_url=None):
        # Load environment variables
        load_dotenv()
        self.db_url = db_url or os.getenv('DATABASE_URL')
        if not self.db_url:
            raise ValueError("DATABASE_URL not found in environment variables")
        # Initialize logger
        self.logger = get_logger(__name__)

    @classmethod
    def from_crawler(cls, crawler):
        return cls()

    def open_spider(self, spider):
        """Initialize database connection when spider opens."""
        init_db(self.db_url)
        self.session = get_db_session(self.db_url)

    def close_spider(self, spider):
        """Close database connection when spider closes."""
        self.session.close()

    def process_item(self, item, spider):
        """Process scraped item and store in PostgreSQL."""
        adapter = ItemAdapter(item)
        raw_url = adapter.get('url')
        url_clean = unquote(raw_url).strip()

        if 'submission_date' in item:
            submission_date = item['submission_date']
            if isinstance(submission_date, datetime):
                item['submission_date'] = submission_date.date()

        self.logger.debug(f"Processing item: {item}")

        # Check if this URL already exists (e.g., shared PDFs across multiple countries)
        existing_by_url = self.session.query(NDCDocumentModel).filter_by(url=url_clean).first()
        if existing_by_url:
            self.logger.warning(f"⚠️ Skipping duplicate URL: {url_clean}")
            raise DropItem(f"Duplicate URL: {url_clean}")

        # Generate doc_id from metadata (same as future file name)
        doc_id = generate_doc_id(item)
        self.logger.debug(f"Generated doc_id: {doc_id}")

        # Get the content from the item and preprocess the sentence chunks
        raw_text = item.get("extracted_text_robust", "")  # Use robust text for chunks
        
        # Example: Split raw_text into sentence chunks and preprocess them
        sentences = raw_text.split("\n")  # Assuming each line is a sentence
        
        # Apply preprocessing to sentence chunks
        processed_sentences = []
        for sentence in sentences:
            # Tokenize the sentence
            tokens = tokenize_sentence(sentence)
            
            # Handle negations
            tokens_with_negations = handle_negations(tokens)
            
            # Remove rare words
            tokens_no_rare = remove_rare_words(tokens_with_negations)
            
            # Handle hyphenated words
            hyphenated_tokens = handle_hyphenated_words(tokens_no_rare)
            
            # Perform NER on the sentence
            entities = extract_entities(sentence)
            
            # Chunk the sentence into meaningful sub-groups
            chunks = chunk_sentence(sentence)
            
            # Store the processed sentence and NER data
            processed_data = {
                "tokens": hyphenated_tokens,
                "entities": entities,
                "chunks": chunks
            }
            processed_sentences.append(processed_data)
        
        # Store the processed chunks in the item
        item["processed_sentences"] = processed_sentences

        # Check if the document already exists
        doc = self.session.query(NDCDocumentModel).filter_by(doc_id=doc_id).first()

        if doc:
            self.logger.debug(f"Document found in database: {doc}. Checking for updates...")
            
            # Update the chunks field
            doc.chunks = processed_sentences
            
            # Clear existing chunks and insert new ones
            self.session.query(DocChunk).filter_by(doc_id=doc_id).delete()
            
            # Insert processed sentence data into DocChunk table
            for idx, processed_sentence in enumerate(processed_sentences):
                chunk = DocChunk(
                    doc_id=doc_id,
                    content=" ".join(processed_sentence["tokens"]),
                    chunk_index=idx,
                    processed_data=processed_sentence
                )
                self.session.add(chunk)
            self.logger.info(f"Added {len(processed_sentences)} chunks to DocChunk table for doc_id: {doc_id}")

        else:
            self.logger.debug(f"Document not found in database. Inserting new document.")
            doc = NDCDocumentModel(
                doc_id=doc_id,
                country=adapter.get('country'),
                title=adapter.get('title'),
                url=url_clean,
                language=adapter.get('language'),
                submission_date=adapter.get('submission_date'),
                file_path=None,       # Will be set by download pipeline (outside scrapy)
                file_size=None,       # Will be set by download pipeline (outside scrapy)
                extracted_text_lazy=item.get("extracted_text_lazy"),
                extracted_text_robust=item.get("extracted_text_robust"),
                chunks=processed_sentences,  # Store the processed chunks
                downloaded_at=None,   # Will be set by download pipeline (outside scrapy)
                processed_at=now_london_time()  # Set processed_at to now
            )
            self.logger.debug(f"Adding document to PostgreSQL: {doc}")
            try:
                self.session.add(doc)
                
                # Insert chunks for new document
                for idx, processed_sentence in enumerate(processed_sentences):
                    chunk = DocChunk(
                        doc_id=doc_id,
                        content=" ".join(processed_sentence["tokens"]),
                        chunk_index=idx,
                        processed_data=processed_sentence
                    )
                    self.session.add(chunk)
                self.logger.info(f"Added {len(processed_sentences)} chunks to DocChunk table for new doc_id: {doc_id}")
                
            except Exception as e:
                single_line_msg = str(e).replace("\n", " ")
                self.logger.error(f"Error adding document to PostgreSQL: {single_line_msg}")
                raise DropItem(f"Failed to add document to PostgreSQL: {single_line_msg}")

        try:
            self.session.commit()
            # Add doc_id back to the item for downstream processing
            item['doc_id'] = doc_id
            self.logger.debug(f"Stored item in PostgreSQL: {item}")
        except Exception as e:
            self.session.rollback()
            self.logger.error(f"Error storing item in PostgreSQL: {e}")
            raise DropItem(f"Failed to store item in PostgreSQL: {e}")
        
        return item

    
class PDFTextExtractionPipeline:
    """Pipeline for extracting text from PDFs using both lazy and robust methods."""
    
    def __init__(self):
        """Initialize the pipeline."""
        settings = get_project_settings()
        self.lazy_dir = os.path.join(settings['PROCESSED_DIRECTORY'], 'lazy')
        self.robust_dir = os.path.join(settings['PROCESSED_DIRECTORY'], 'robust')

    @classmethod
    def from_crawler(cls, crawler):
        return cls()

    def process_item(self, item, spider):
        """
        Extract text from PDFs using both lazy and robust methods.
        
        :param item: The item to process.
        :param spider: The current spider.
        """
        file_path = item.get("file_path")
        if not file_path:
            raise DropItem(f"Missing file path for document {item['url']}")
        
        self.logger.debug(f"Processing PDF text extraction for: {file_path}")
        
        # Extract text using both lazy and robust methods
        if file_path.endswith('.pdf'):
            # Extract using lazy method
            lazy_text = extract_text_lazy(file_path)
            
            # Extract using robust method
            robust_text = extract_text_robust(file_path)
            
            # Save lazy extraction
            filename = os.path.splitext(os.path.basename(file_path))[0]
            lazy_path = os.path.join(self.lazy_dir, f"{filename}.txt")
            with open(lazy_path, 'w', encoding='utf-8') as f:
                f.write(lazy_text)
            self.logger.debug(f"Saved lazy extraction to: {lazy_path}")
            
            # Save robust extraction
            robust_path = os.path.join(self.robust_dir, f"{filename}.txt")
            with open(robust_path, 'w', encoding='utf-8') as f:
                f.write(robust_text)
            self.logger.debug(f"Saved robust extraction to: {robust_path}")
            
            # Store both in the item for downstream processing
            item["extracted_text_lazy"] = lazy_text
            item["extracted_text_robust"] = robust_text
          
        return item


class WordDocumentTextExtractionPipeline:
    """Pipeline for extracting text from Word Documents using both lazy and robust methods."""

    def process_item(self, item, spider):
        """
        Extract text from Word docs using both lazy and robust methods.
        """
        file_path = item.get("file_path")
        if not file_path:
            raise DropItem(f"Missing file path for document {item['url']}")

        self.logger.debug(f"Processing Word document text extraction for: {file_path}")
        
        # Check if the file is a Word document (docx)
        if file_path.endswith('.docx'):
            # Process with both lazy and robust methods
            chunk_and_store_worddoc(file_path, "lazy")
            chunk_and_store_worddoc(file_path, "robust")
            
            self.logger.debug(f"Word document text extracted and saved for: {file_path}")
        
        return item

class EmbeddingPipeline:
    """Pipeline for creating and storing embeddings for document chunks."""
    
    def __init__(self):
        self.model = None
        self.vector_size = 100
        
    def open_spider(self, spider):
        """Initialize the Word2Vec model when the spider starts."""
        # Load or create Word2Vec model
        self.model = Word2Vec(vector_size=self.vector_size, window=5, min_count=1, workers=4)
        
    def process_item(self, item, spider):
        """Process chunks and add embeddings."""
        # Get chunks from the item
        chunks = item.get('chunks', [])
        
        # Create sentences for training
        sentences = []
        for chunk in chunks:
            if isinstance(chunk, dict) and 'content' in chunk:
                # Preprocess the text
                text = chunk['content'].lower()
                # Split into words
                words = text.split()
                sentences.append(words)
        
        # Update the model with new sentences
        if sentences:
            self.model.build_vocab(sentences, update=True)
            self.model.train(sentences, total_examples=len(sentences), epochs=1)
        
        # Add embeddings to chunks
        for chunk in chunks:
            if isinstance(chunk, dict) and 'content' in chunk:
                # Get embedding for the chunk
                text = chunk['content'].lower()
                words = text.split()
                if words:
                    # Average word vectors to get chunk embedding
                    word_vectors = [self.model.wv[word] for word in words if word in self.model.wv]
                    if word_vectors:
                        chunk['embedding'] = np.mean(word_vectors, axis=0).tolist()
        
        return item
    
    def close_spider(self, spider):
        """Clean up when the spider closes."""
        if self.model:
            # Save the model if needed
            self.model.save("models/word2vec_ndc.model")