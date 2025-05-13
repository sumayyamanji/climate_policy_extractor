"""
SQLAlchemy models for the climate policy extractor.
"""
import zoneinfo
from datetime import datetime, date

from sqlalchemy import create_engine, Column, String, Integer, DateTime, Float, Text, Date, ForeignKey, func, ARRAY
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship

# Using the logger from logger_setup
from climate_policy_extractor.logger_setup import get_logger
from .utils import now_london_time

Base = declarative_base()
logger = get_logger(__name__)

class NDCDocumentModel(Base):
    """SQLAlchemy model for NDC documents."""
    __tablename__ = 'documents'

    doc_id = Column(String, primary_key=True)

    # Metadata fields
    scraped_at = Column(DateTime, default=now_london_time)
    downloaded_at = Column(DateTime, nullable=True)
    processed_at = Column(DateTime, nullable=True)
    
    # Download attempt tracking
    last_download_attempt = Column(DateTime, nullable=True)
    download_error = Column(String, nullable=True)  # Store error message if download failed
    download_attempts = Column(Integer, default=0)  # Count number of attempts

    country = Column(String, nullable=False)
    title = Column(String)
    url = Column(String, unique=True, nullable=False)
    language = Column(String)
    submission_date = Column(Date)
    file_path = Column(String)
    file_size = Column(Float)
    extracted_text_lazy = Column(Text, nullable=True)
    extracted_text_robust = Column(Text, nullable=True)
    chunks = Column(JSONB, nullable=True)

    created_at = Column(DateTime(timezone=True), default=now_london_time)
    updated_at = Column(DateTime(timezone=True), 
                        default=now_london_time,
                        onupdate=now_london_time)
    
    # Relationship to chunks (will be populated by standalone processing)
    doc_chunks = relationship("DocChunk", back_populates="document")
                        
    def __repr__(self):
        obj = (
            f"NDCDocumentModel(doc_id={self.doc_id}, "
            f"country={self.country}, "
            f"title={self.title}, "
            f"url={self.url}, "
            f"language={self.language}, "
            f"submission_date={self.submission_date}, "
            f"scraped_at={self.scraped_at})"
        )
        return obj
    
class DocChunk(Base):
    """Model for document chunks created during processing."""
    __tablename__ = 'document_chunks'

    id = Column(String, primary_key=True)  # UUID or similar
    doc_id = Column(String, ForeignKey('documents.doc_id'), nullable=False)
    
    # Chunk content and metadata
    content = Column(Text, nullable=False)
    chunk_index = Column(Integer, nullable=False)  # Order in document
    
    # Consolidated processed data storage
    processed_data = Column(JSONB, nullable=True)  # Contains tokens, entities, chunks, etc.
    
    # Optional metadata about the chunk
    chunk_metadata = Column(JSONB, nullable=True)  # For flexible metadata storage
    
    # New fields
    section_heading = Column(String, nullable=True)  # Section heading for the chunk
    page_number = Column(Integer, nullable=True)  # Page number of the chunk
    paragraph_number = Column(Integer, nullable=True)  # Paragraph number of the chunk
    paragraph_id = Column(String, nullable=True)  # Paragraph ID of the chunk
    source_file = Column(String, nullable=True)  # Source file name
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), default=now_london_time)
    updated_at = Column(DateTime(timezone=True), 
                        default=now_london_time,
                        onupdate=now_london_time)
    
    # Relationship back to document
    document = relationship("NDCDocumentModel", back_populates="doc_chunks")

    def __repr__(self):
        return f"DocChunk(id={self.id}, doc_id={self.doc_id}, chunk_index={self.chunk_index})"


class NDCCountryModel(Base):
    """Model for countries listed in the NDC registry."""
    __tablename__ = 'countries'

    name = Column(String, primary_key=True)

    def __repr__(self):
        return f"NDCCountryModel(name={self.name})"


def get_db_session(database_url):
    """Create database session."""
    logger.debug(f"Creating database session for {database_url}")
    engine = create_engine(database_url)
    Session = sessionmaker(bind=engine)
    return Session()

def init_db(database_url):
    """Initialize database tables."""
    engine = create_engine(database_url)
    Base.metadata.create_all(engine)


class PolicyExtraction(Base):
    __tablename__ = 'policy_extractions'
    
    id = Column(Integer, primary_key=True)
    doc_id = Column(String, nullable=False)
    chunk_id = Column(String, nullable=True)
    target_type = Column(String, nullable=False)
    target_value = Column(Float, nullable=False)
    target_unit = Column(String, nullable=False)
    target_year = Column(Integer, nullable=False)
    conditions = Column(ARRAY(String), nullable=True)
    scope = Column(String, nullable=True)
    sectors = Column(ARRAY(String), nullable=True)
    confidence = Column(Float, nullable=False)
    page_number = Column(Integer, nullable=True)
    paragraph_number = Column(Integer, nullable=True)
    source_file = Column(String, nullable=True)
    paragraph_id = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

