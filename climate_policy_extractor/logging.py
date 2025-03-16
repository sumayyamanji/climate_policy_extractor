"""
Centralized logging configuration for the climate policy extractor.
"""
import logging
import colorlog
from scrapy.utils.project import get_project_settings

def setup_colored_logging(logger=None):
    """Set up colored logging for both custom and Scrapy loggers."""
    settings = get_project_settings()
    
    # Create a colored formatter
    formatter = colorlog.ColoredFormatter(
        "%(log_color)s%(asctime)s [%(name)s] %(levelname)s:%(reset)s %(white)s%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        log_colors={
            'DEBUG': 'cyan',
            'INFO': 'green',
            'WARNING': 'yellow',
            'ERROR': 'red',
            'CRITICAL': 'red,bg_white',
        }
    )

    # If LOG_FILE is set, add a file handler with non-colored output
    if settings.get('LOG_FILE'):
        file_handler = logging.FileHandler(settings.get('LOG_FILE'))
        file_handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        ))
        if logger:
            logger.addHandler(file_handler)
        else:
            logging.getLogger().addHandler(file_handler)

    # Add console handler with colored output if stdout/stderr logging is enabled
    if settings.get('LOG_STDOUT', True) or settings.get('LOG_STDERR', True):
        console_handler = colorlog.StreamHandler()
        console_handler.setFormatter(formatter)
        if logger:
            logger.addHandler(console_handler)
        else:
            logging.getLogger().addHandler(console_handler)

    # Set log level from settings
    log_level = settings.get('LOG_LEVEL', 'INFO')
    if logger:
        logger.setLevel(log_level)
    else:
        logging.getLogger().setLevel(log_level)

def get_logger(name):
    """
    Get a logger with colored formatting.
    Use this instead of logging.getLogger() throughout the project.
    
    Args:
        name: The name of the logger, typically __name__
        
    Returns:
        A configured logger instance with colored output
    """
    logger = logging.getLogger(name)
    setup_colored_logging(logger)
    return logger 