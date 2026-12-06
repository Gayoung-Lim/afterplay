
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

MODEL_ROOT = Path("/opt/models")
QWEN_DIR = MODEL_ROOT / "qwen"
SENTIMENT_DIR = MODEL_ROOT / "sentiment"

QWEN_DIR.mkdir(parents=True, exist_ok=True)
SENTIMENT_DIR.mkdir(parents=True, exist_ok=True)

# Qwen3.5-0.8B GGUF
qwen_file = hf_hub_download(
    repo_id="notschmee/Qwen3.5-0.8B-GGUF",
    filename="Qwen3.5-0.8B-Q4_K_M.gguf",
    local_dir=str(QWEN_DIR),
)

shutil.move(
    qwen_file,
    str(QWEN_DIR / "model.gguf"),
)

# Pretrained multilingual sentiment classifier
snapshot_download(
    repo_id="Horizon-Labs/multilingual-sentiment-small",
    local_dir=str(SENTIMENT_DIR),
    allow_patterns=[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "onnx/model_quantized.onnx*",
        "*.model",
        "README.md",
        "LICENSE*",
    ],
)

assert (QWEN_DIR / "model.gguf").is_file()
assert (SENTIMENT_DIR / "tokenizer.json").is_file()
assert (
    SENTIMENT_DIR / "onnx/model_quantized.onnx"
).is_file()

print("Model download completed.")

assert (
    SENTIMENT_DIR / "config.json"
).is_file()

assert (
    SENTIMENT_DIR / "tokenizer.json"
).is_file()

assert (
    SENTIMENT_DIR / "onnx/model_quantized.onnx"
).is_file()

print("All required model files verified.")
