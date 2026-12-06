
import os


APP_ENV = os.getenv("APP_ENV", "production")
TABLE_NAME = os.getenv("TABLE_NAME", "afterplay-feedback")
PROJECT_ID = os.getenv("PROJECT_ID", "AFTERPLAY")
INDEX_NAME = "ProjectCreatedAtIndex"

QWEN_MODEL_PATH = os.getenv(
    "QWEN_MODEL_PATH",
    "/opt/models/qwen/model.gguf",
)

LLAMA_SERVER_PATH = os.getenv(
    "LLAMA_SERVER_PATH",
    "/opt/llama/bin/llama-server",
)

SENTIMENT_MODEL_PATH = os.getenv(
    "SENTIMENT_MODEL_PATH",
    "/opt/models/sentiment/onnx/model_quantized.onnx",
)

SENTIMENT_TOKENIZER_PATH = os.getenv(
    "SENTIMENT_TOKENIZER_PATH",
    "/opt/models/sentiment/tokenizer.json",
)

SENTIMENT_CONFIG_PATH = os.getenv(
    "SENTIMENT_CONFIG_PATH",
    "/opt/models/sentiment/config.json",
)

LLAMA_HOST = "127.0.0.1"
LLAMA_PORT = 8081
LLAMA_BASE_URL = f"http://{LLAMA_HOST}:{LLAMA_PORT}"

LLM_CONTEXT_LENGTH = int(
    os.getenv("LLM_CONTEXT_LENGTH", "2048")
)

LLM_MAX_NEW_TOKENS = int(
    os.getenv("LLM_MAX_NEW_TOKENS", "256")
)

LLM_THREADS = int(os.getenv("LLM_THREADS", "3"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))

LLM_STARTUP_TIMEOUT = int(
    os.getenv("LLM_STARTUP_TIMEOUT", "45")
)

LLM_REQUEST_TIMEOUT = int(
    os.getenv("LLM_REQUEST_TIMEOUT", "60")
)

MAX_INPUT_LENGTH = int(
    os.getenv("MAX_INPUT_LENGTH", "2000")
)

MAX_KEYWORDS = int(os.getenv("MAX_KEYWORDS", "3"))

SENTIMENT_MAX_LENGTH = int(
    os.getenv("SENTIMENT_MAX_LENGTH", "512")
)

SENTIMENT_THRESHOLD = float(
    os.getenv("SENTIMENT_THRESHOLD", "0.60")
)

ORT_INTRA_OP_THREADS = int(
    os.getenv("ORT_INTRA_OP_THREADS", "1")
)

ORT_INTER_OP_THREADS = int(
    os.getenv("ORT_INTER_OP_THREADS", "1")
)

ENABLE_SIMILARITY_SEARCH = (
    os.getenv("ENABLE_SIMILARITY_SEARCH", "false").lower()
    == "true"
)

SIMILARITY_MAX_CANDIDATES = 100
SIMILARITY_TOP_K = 5
SIMILARITY_THRESHOLD = 0.25

MODEL_VERSION = "afterplay-nlp-v0.2.0"
PIPELINE_VERSION = "2.0.0"

GENERATION_MODEL = "Qwen3.5-0.8B-Q4_K_M"
SENTIMENT_MODEL = "multilingual-sentiment-small-int8"

CATEGORIES = (
    "bug_report",
    "feature_request",
    "praise",
    "other",
)

SENTIMENTS = (
    "negative",
    "neutral",
    "positive",
)

ADMIN_GROUP = os.getenv("ADMIN_GROUP", "admin")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
CORS_ORIGIN = os.getenv("CORS_ORIGIN", "")

