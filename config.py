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