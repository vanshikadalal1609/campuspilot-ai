from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC_PATH = ROOT / "docs" / "source.pdf"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
DEFAULT_CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
TOP_K = 4
MIN_SIMILARITY = 0.08
MODEL_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
MODEL_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
