"""
SQLAlchemy models for the climate policy extractor.
"""
import logging
import zoneinfo

from datetime import datetime

from sqlalchemy import create_engine, Column, String, DateTime, Float, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

from .logging import setup_colored_logging

Base = declarative_base()

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)
setup_colored_logging(logger)

def now_london_time():
    """Get current time in London timezone."""
    london_tz = zoneinfo.ZoneInfo('Europe/London')
    return datetime.now(london_tz)

class NDCDocumentModel(Base):
    """SQLAlchemy model for NDC documents."""
    __tablename__ = 'documents'

    doc_id = Column(String, primary_key=True)
    country = Column(String, nullable=False)
    title = Column(String)
    url = Column(String, unique=True, nullable=False)
    language = Column(String)
    submission_date = Column(DateTime)
    download_date = Column(DateTime)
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
            f"download_date={self.download_date})"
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

