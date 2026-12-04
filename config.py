from pathlib import Path

### FILE PATHS
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


CORPUS_POOL_PATH = OUTPUT_DIR / "corpus_pool.jsonl"
CORPUS_STATS_PATH = OUTPUT_DIR / "corpus_pool_stats.json"
BM25_INDEX_PATH = OUTPUT_DIR / "bm25_index"

### DATA SPLITS
HELDOUT_IDS_PATH = OUTPUT_DIR / "heldout_ids.json"

### LLM SETTINGS
ENV_PATH = PROJECT_ROOT / ".env"
MODEL_NAME = "mistral-small-latest"
TEMPERATURE = 0.0
LLM_RANDOM_SEED = 42
ANSWER_MAX_TOKENS = 64
GAP_MAX_TOKENS = 512
API_TIMEOUT_MS = 60000