"""
SQLAlchemy models for the climate policy extractor.
"""
import zoneinfo
from datetime import datetime, date

from sqlalchemy import create_engine, Column, String, DateTime, Float, Text, Date
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

from .logging import get_logger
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

    country = Column(String, nullable=False)
    title = Column(String)
    url = Column(String, unique=True, nullable=False)
    language = Column(String)
    submission_date = Column(Date)
    file_path = Column(String)
    file_size = Column(Float)
    extracted_text = Column(Text, nullable=True)
    chunks = Column(JSONB, nullable=True)

    created_at = Column(DateTime(timezone=True), default=now_london_time)
    updated_at = Column(DateTime(timezone=True), 
                        default=now_london_time,
                        onupdate=now_london_time)
                        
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

