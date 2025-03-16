"""
Common management tasks for the climate policy extractor.
"""
import os
import click
import subprocess

from pathlib import Path
from scrapy.crawler import CrawlerProcess
from scrapy.utils.project import get_project_settings
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

from climate_policy_extractor.models import Base
from climate_policy_extractor.spiders.ndc_spider import NDCSpider

# Load environment variables
load_dotenv()
DATABASE_URL = os.getenv('DATABASE_URL')

if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in environment variables")

@click.group()
def cli():
    """Management commands for the climate policy extractor."""
    pass

def create_engine_and_extension():
    """Create the database engine and vector extension."""
    engine = create_engine(DATABASE_URL)
    click.echo("Creating vector extension...")
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        conn.commit()
    return engine

@cli.command()
@click.option('--download/--no-download', default=False, 
              help='Whether to download PDFs (default: False)')
def crawl(download):
    """Run the NDC spider to collect document metadata."""
    settings = get_project_settings()
    
    if not download:
        # Remove the DocumentDownloadPipeline if --no-download
        settings['ITEM_PIPELINES'] = {
            'climate_policy_extractor.pipelines.PostgreSQLPipeline': 300
        }
        click.echo("Running crawler (metadata only, no downloads)...")
    else:
        click.echo("Running crawler with document downloads...")
    
    process = CrawlerProcess(settings)
    process.crawl(NDCSpider)
    process.start()

@cli.command()
@click.option('--tail', '-t', is_flag=True, help='Tail the log file')
@click.option('--clear', '-c', is_flag=True, help='Clear the log file')
@click.option('--lines', '-n', default=10, help='Number of lines to show')
def logs(tail, clear, lines):
    """View or manage the scrapy log file."""
    settings = get_project_settings()
    log_file = settings.get('LOG_FILE')
    
    if not log_file or not os.path.exists(log_file):
        click.echo("No log file found.")
        return
    
    if clear:
        if click.confirm('Are you sure you want to clear the log file?'):
            open(log_file, 'w').close()
            click.echo("Log file cleared.")
        return
    
    if tail:
        # Use subprocess to tail the file
        click.echo(f"Tailing log file (Ctrl+C to stop)...")
        try:
            subprocess.run(['tail', '-f', log_file])
        except KeyboardInterrupt:
            click.echo("\nStopped tailing log file.")
        except FileNotFoundError:
            # For Windows systems where tail isn't available
            click.echo("Tail command not available. Showing last few lines instead:")
            with open(log_file, 'r') as f:
                click.echo(''.join(f.readlines()[-lines:]))
    else:
        # Show last N lines
        with open(log_file, 'r') as f:
            click.echo(''.join(f.readlines()[-lines:]))

@cli.command()
def recreate_db():
    """Recreate the database from scratch (WARNING: destructive operation)."""
    engine = create_engine_and_extension()
    
    # Drop all tables
    click.echo("Dropping all tables...")
    Base.metadata.drop_all(engine)
    
    # Recreate all tables
    click.echo("Recreating all tables...")
    Base.metadata.create_all(engine)
    
    click.echo("Database recreated successfully!")

@cli.command()
def init_db():
    """Initialize the database (safe operation, won't drop existing tables)."""
    engine = create_engine_and_extension()
    
    # Create tables if they don't exist
    click.echo("Creating tables if they don't exist...")
    Base.metadata.create_all(engine)
    
    click.echo("Database initialized successfully!")

@cli.command()
def drop_db():
    """Drop all tables from the database (WARNING: destructive operation)."""
    if click.confirm('Are you sure you want to drop all tables? This cannot be undone!'):
        engine = create_engine(DATABASE_URL)
        
        # Drop all tables
        click.echo("Dropping all tables...")
        Base.metadata.drop_all(engine)
        
        click.echo("Database tables dropped successfully!")
    else:
        click.echo("Operation cancelled.")

@cli.command()
def list_tables():
    """List all tables in the database."""
    engine = create_engine(DATABASE_URL)
    
    # Get all table names
    with engine.connect() as conn:
        tables = Base.metadata.tables.keys()
        
        if not tables:
            click.echo("No tables found in the database.")
            return
        
        click.echo("\nTables in the database:")
        for table in tables:
            # Get row count
            result = conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
            count = result.scalar()
            click.echo(f"- {table} ({count} rows)")

if __name__ == '__main__':
    cli() 