
import hashlib
import re
import unicodedata

from html.parser import HTMLParser


EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+82[\s.-]?|0)"
    r"1[016789][\s.-]?\d{3,4}[\s.-]?\d{4}(?!\d)"
)

IP_PATTERN = re.compile(
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
)

RRN_PATTERN = re.compile(
    r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)"
)


class TextHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def get_text(self):
        return " ".join(self.parts)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)

    parser = TextHTMLParser()
    parser.feed(text)
    parser.close()

    text = parser.get_text()
    text = re.sub(r"\s+", " ", text).strip()

    return text


def mask_pii(text: str) -> str:
    text = EMAIL_PATTERN.sub("[EMAIL]", text)
    text = PHONE_PATTERN.sub("[PHONE]", text)
    text = RRN_PATTERN.sub("[PERSONAL_ID]", text)
    text = IP_PATTERN.sub("[IP]", text)

    return text


def generate_input_hash(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def preprocess(text: str) -> tuple[str, str]:
    normalized = normalize_text(text)

    if not normalized:
        raise ValueError("EMPTY_INPUT")

    input_hash = generate_input_hash(normalized)
    masked_text = mask_pii(normalized)

    return masked_text, input_hash

