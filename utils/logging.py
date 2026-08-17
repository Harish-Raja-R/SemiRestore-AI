"""Logging configuration."""
import logging
from pathlib import Path
from typing import Optional


def setup_logging(
    log_dir: Optional[Path] = None,
    level: int = logging.INFO
) -> None:
    """Configure logging for the project.
    
    Args:
        log_dir: Directory to save log files (optional)
        level: Logging level
    """
    # Remove existing handlers
    logging.root.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    
    # File handler (if log_dir specified)
    file_handler = None
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / 'training.log'
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
    
    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.addHandler(console_handler)
    
    if file_handler is not None:
        root_logger.addHandler(file_handler)
    
    # Suppress verbose libraries
    logging.getLogger('PIL').setLevel(logging.WARNING)
    logging.getLogger('numpy').setLevel(logging.WARNING)
