from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy import MetaData, Table

# Database connection string (update with your credentials)
DATABASE_URL = "postgresql://climate:climate@localhost:5433/climate"

# Set up the database connection
engine = create_engine(DATABASE_URL)
Session = sessionmaker(bind=engine)
session = Session()

# Reflect the existing database schema
metadata = MetaData()
metadata.reflect(bind=engine)

# Get the table object for the 'document_chunks' table
document_chunks = Table('document_chunks', metadata, autoload_with=engine)

# Delete all rows in the 'document_chunks' table
session.query(document_chunks).delete()
session.commit()

print("All chunks have been cleared from the database.")
