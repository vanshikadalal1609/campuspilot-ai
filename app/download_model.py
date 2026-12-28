from huggingface_hub import hf_hub_download
from config import MODEL_DIR, MODEL_REPO, MODEL_FILE

MODEL_DIR.mkdir(parents=True, exist_ok=True)
path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, local_dir=MODEL_DIR)
print(f"Model ready: {path}")
