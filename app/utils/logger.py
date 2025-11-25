import logging
import sys
from pythonjsonlogger import jsonlogger

def setup_logging():
    """Configure le logging structuré"""
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Formateur JSON
    formatter = jsonlogger.JsonFormatter(
        '%(asctime)s %(levelname)s %(name)s %(message)s'
    )
    
    # Handler console
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    return logger

def get_logger(name: str):
    """Retourne un logger configuré"""
    return logging.getLogger(name)