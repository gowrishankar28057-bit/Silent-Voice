"""Face module with a stable flat CLI across the project directories."""
from pathlib import Path
__path__.extend(str(Path(__file__).parent / p) for p in ("models", "training", "preprocessing", "inference", "validation", "mathematics"))
__path__.append(str(Path(__file__).parent / "models/legacy_arpt"))
