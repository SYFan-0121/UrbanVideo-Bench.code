"""Extract the model's answer without mistaking prose for an option."""

import re

# 只接受独立的答案行，兼容模型的 Answer: Option: [X] 等明确标签。
_EXPLICIT_OPTION = re.compile(
    r"(?im)^[ \t]*(?:Option[ \t]*:[ \t]*|(?:(?:Final[ \t]+)?Answer|Choice)[ \t]*:[ \t]*(?:Option[ \t]*:[ \t]*)?)"
    r"(?:\[([A-G])[ \t]*\]|([A-G]))[ \t]*$"
)
_BARE_OPTION = re.compile(r"(?m)^[ \t]*(?:\[([A-G])[ \t]*\]|([A-G]))[ \t]*$")


def extract_option(text: str, num_options: int = 7) -> str | None:
    """Accept a labeled answer or a standalone uppercase letter on its own line."""
    if not isinstance(text, str):
        return None
    text = text.replace("\r\n", "\n")
    match = _EXPLICIT_OPTION.search(text) or _BARE_OPTION.search(text)
    if not match:
        return None
    letter = (match[1] or match[2]).upper()
    return letter if ord(letter) - ord("A") < num_options else None
