"""
Email Intelligence Platform — Source Package

This package contains the core ML pipeline, NLP processing,
model training, evaluation, prediction, and explainability modules.

All modules follow clean architecture principles:
- No module imports from app/ or scripts/
- Each module has a single, well-defined responsibility
- All side effects (file I/O, logging) are explicit

Import example:
    from src.config import PATHS, DATA, NLP, MODEL
    from src.logger import get_logger
"""
