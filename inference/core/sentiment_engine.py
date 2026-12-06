
import json
import threading

import numpy as np
import onnxruntime as ort

from tokenizers import Tokenizer

from config import (
    SENTIMENT_MODEL_PATH,
    SENTIMENT_TOKENIZER_PATH,
    SENTIMENT_CONFIG_PATH,
    SENTIMENT_MAX_LENGTH,
    ORT_INTRA_OP_THREADS,
    ORT_INTER_OP_THREADS,
    SENTIMENTS,
)

from schemas import SentimentOutput


class SentimentEngine:
    def __init__(self):
        self.session = None
        self.tokenizer = None
        self.id2label = None
        self.lock = threading.Lock()

    def load(self):
        with self.lock:
            if self.session is not None:
                return

            with open(
                SENTIMENT_CONFIG_PATH,
                encoding="utf-8",
            ) as file:
                config = json.load(file)

            id2label = {
                int(key): str(value).lower()
                for key, value in config["id2label"].items()
            }

            if set(id2label.values()) != set(SENTIMENTS):
                raise RuntimeError(
                    "Unexpected sentiment labels"
                )

            tokenizer = Tokenizer.from_file(
                SENTIMENT_TOKENIZER_PATH
            )

            tokenizer.no_padding()

            tokenizer.enable_truncation(
                max_length=SENTIMENT_MAX_LENGTH
            )

            options = ort.SessionOptions()

            options.intra_op_num_threads = (
                ORT_INTRA_OP_THREADS
            )

            options.inter_op_num_threads = (
                ORT_INTER_OP_THREADS
            )

            options.execution_mode = (
                ort.ExecutionMode.ORT_SEQUENTIAL
            )

            options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )

            session = ort.InferenceSession(
                SENTIMENT_MODEL_PATH,
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )

            self.id2label = id2label
            self.tokenizer = tokenizer
            self.session = session

    def predict(self, text: str) -> SentimentOutput:
        self.load()

        encoded = self.tokenizer.encode(
            text,
            add_special_tokens=True,
        )

        available_inputs = {
            "input_ids": encoded.ids,
            "attention_mask": encoded.attention_mask,
            "token_type_ids": encoded.type_ids,
            "position_ids": list(
                range(len(encoded.ids))
            ),
        }

        model_inputs = {}

        for item in self.session.get_inputs():
            if item.name not in available_inputs:
                raise RuntimeError(
                    f"Unsupported ONNX input: {item.name}"
                )

            dtype = (
                np.int32
                if item.type == "tensor(int32)"
                else np.int64
            )

            model_inputs[item.name] = np.array(
                [available_inputs[item.name]],
                dtype=dtype,
            )

        output_names = [
            item.name
            for item in self.session.get_outputs()
        ]

        output_name = (
            "logits"
            if "logits" in output_names
            else output_names[0]
        )

        outputs = self.session.run(
            [output_name],
            model_inputs,
        )

        logits = np.asarray(
            outputs[0][0],
            dtype=np.float64,
        )

        if logits.shape != (len(self.id2label),):
            raise RuntimeError("Invalid sentiment logits")

        if not np.all(np.isfinite(logits)):
            raise RuntimeError("Non-finite sentiment logits")

        exp_logits = np.exp(logits - np.max(logits))
        probabilities = exp_logits / exp_logits.sum()

        predicted_id = int(np.argmax(probabilities))

        return SentimentOutput(
            sentiment=self.id2label[predicted_id],
            sentiment_confidence=round(
                float(probabilities[predicted_id]),
                4,
            ),
        )


sentiment_engine = SentimentEngine()

