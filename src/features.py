"""Text handling shared by dataset preparation and future prediction pipelines."""

MAX_TEXT_LENGTH = 1000


def normalize_text(text: str) -> str:
    """Trim boundary whitespace; preserve case, Unicode and internal content."""
    if not isinstance(text, str):
        raise TypeError("Text must be a Unicode string")
    return text.strip()


def validate_text(text: str) -> str:
    """Return normalized input or reject it according to the task contract."""
    text = normalize_text(text)
    if not text:
        raise ValueError("Text must not be empty")
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError("Text must contain at most 1000 characters")
    if not any(char.isalpha() for char in text):
        raise ValueError("Text must contain at least one letter")
    return text
