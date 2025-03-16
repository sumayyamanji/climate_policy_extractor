"""
Scrapy settings for climate_policy_extractor project.
"""
import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

BOT_NAME = "climate_policy_extractor"

SPIDER_MODULES = ["climate_policy_extractor.spiders"]
NEWSPIDER_MODULE = "climate_policy_extractor.spiders"

# Crawl responsibly by identifying yourself on the user-agent
# USER_AGENT = "climate_policy_extractor (+https://lse-dsi.github.io/DS205/)"

ITEM_PIPELINES = {
    'climate_policy_extractor.pipelines.DocumentDownloadPipeline': 100,
    # TODO: You can choose to add another pipeline here to do the 
    #       text extraction and chunking whenever you run the crawler
    # 'climate_policy_extractor.pipelines.PDFTextExtractionPipeline': 200
}

AUTOTHROTTLE_ENABLED = True
AUTOTHROTTLE_START_DELAY = 3
AUTOTHROTTLE_MAX_DELAY = 10

# Obey robots.txt rules
ROBOTSTXT_OBEY = True

# Set settings whose default value is deprecated to a future-proof value
REQUEST_FINGERPRINTER_IMPLEMENTATION = "2.7"
TWISTED_REACTOR = "twisted.internet.asyncioreactor.AsyncioSelectorReactor"
FEED_EXPORT_ENCODING = "utf-8"

# Custom settings for the project
PROJECT_ROOT = Path(__file__).parent.parent

default_download_dir = os.path.join(PROJECT_ROOT, 'data', 'pdfs')
default_processed_dir = os.path.join(PROJECT_ROOT, 'data', 'processed')

DOWNLOAD_DIRECTORY = os.getenv('DOWNLOAD_DIRECTORY', default_download_dir)
PROCESSED_DIRECTORY = os.getenv('PROCESSED_DIRECTORY', default_processed_dir)

# Logging settings
default_log_file = os.path.join(PROJECT_ROOT, 'scrapy.log')

LOG_FILE = os.getenv('LOG_FILE', default_log_file)
LOG_ENABLED = True
LOG_LEVEL = 'DEBUG'
LOG_STDOUT = False  # Don't log stdout
LOG_STDERR = False  # Don't log stderr
LOG_FILE_APPEND = True  # Start fresh log each time
LOG_FORMAT = '%(asctime)s [%(name)s] %(levelname)s: %(message)s'
LOG_DATEFORMAT = '%Y-%m-%d %H:%M:%S'

FEEDS = {
    'data/output.jsonl': {
        'format': 'jsonlines',
        'encoding': 'utf8',
        'store_empty': True,
        'overwrite': True,
    },
}

# Files Pipeline settings
FILES_STORE = DOWNLOAD_DIRECTORY
FILES_EXPIRES = 365  # Files will not expire for 1 year
MEDIA_ALLOW_REDIRECTS = True

# Create necessary directories
for directory in [DOWNLOAD_DIRECTORY, PROCESSED_DIRECTORY]:
    os.makedirs(directory, exist_ok=True) 