"""Central settings. Override any of these with environment variables (or a .env file locally)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"    # put the Act PDF(s) here
INDEX_DIR = ROOT / "index"  # built by ingest.py, committed and shipped with the app

# Embeddings run locally (Groq has no embeddings API).
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-base-en-v1.5")
# bge models work best when the *query* (not the passages) carries this prefix.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Groq chat models. Groq retires models from time to time: check console.groq.com/docs/models.
# Free-plan limits are per model (10 req/min, 100 req/day, 8K tokens/min each), so when the
# main model is rate-limited, slow or down we retry once on the fallback, which has its own separate quota.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")  # "" to disable
GROQ_TIMEOUT = 20  # seconds without any reply before trying the other model
# gpt-oss models "think" before answering, and those hidden tokens count against the quota.
# "low" was tried: it misread s.197 and filled gaps from memory. "medium" fixed most of that for ~1s more.
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "medium")
MAX_ANSWER_TOKENS = 2000  # includes the hidden reasoning

# Chunking / retrieval. A question costs very roughly 6K tokens on the main model (prompt, excerpts,
# history, reasoning, answer), so expect about 1 question a minute within 8K tokens per minute.
MAX_CHUNK_CHARS = 1200  # long sections are split into pieces of about this size
CHUNK_OVERLAP = 150
PRIOR_BOOST = 0.05      # added to the (0-2) score of sections the previous answer used
TOP_SECTIONS = 5        # distinct sections of the Act passed to the LLM per question
TOP_DEFINITIONS = 2     # plus the best-matching definitions from section 2
CONTEXT_CHARS = 10000    # total excerpt size after adding neighbouring parts of each hit section

# Before searching, a small model rewrites the question into the Act's legal terms (one short extra
# call per question, on a third model so it has its own quota). Set QUERY_REWRITE=0 to turn it off.
QUERY_REWRITE = os.getenv("QUERY_REWRITE", "1") != "0"
REWRITE_MODEL = os.getenv("REWRITE_MODEL", "qwen/qwen3.8-27b")
HISTORY_TURNS = 2       # previous messages sent along, for follow-up questions
HISTORY_CHARS = 1500    # each previous message is cut to this length

ACT_NAME = "Income-tax Act, 2025"
