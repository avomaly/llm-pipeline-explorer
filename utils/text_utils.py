"""
Text and Token Visualization Utilities
Generates interactive, color-coded HTML badges for tokens,
formats byte representations, and handles input length validation.
"""

import html
from dataclasses import dataclass
from typing import List, Optional, Tuple
from config import TOKEN_PALETTE


@dataclass
class ValidationResult:
    text: str
    is_truncated: bool
    message: str


def validate_input_text(text: str, max_chars: int = 1000) -> ValidationResult:
    """
    Sanitizes user input, warns on empty strings or overly long inputs,
    and returns a clean, truncated string suitable for CPU processing.
    """
    stripped = text.strip() if text else ""
    if not stripped:
        return ValidationResult(text="", is_truncated=False, message="Please enter some text or select a preset to analyze.")

    if len(stripped) > max_chars:
        truncated = stripped[:max_chars]
        warning_msg = (
            f"Input text exceeded {max_chars} characters ({len(stripped)} chars). "
            f"Truncated for smooth CPU execution."
        )
        return ValidationResult(text=truncated, is_truncated=True, message=warning_msg)

    return ValidationResult(text=stripped, is_truncated=False, message="")


def format_token_display_string(token_str: str) -> str:
    """
    Makes invisible characters (such as GPT-2's leading space 'Ġ' or raw spaces)
    visually explicit for students.
    """
    # GPT-2 / Hugging Face uses 'Ġ' (\u0120) to represent a leading whitespace
    if token_str.startswith("Ġ"):
        return f"␣{token_str[1:]}"
    elif token_str.startswith(" "):
        return f"␣{token_str[1:]}"
    elif token_str == "\n":
        return "\\n (newline)"
    elif token_str == "\t":
        return "\\t (tab)"
    return token_str


def get_byte_representation(token_str: str) -> str:
    """
    Returns the hexadecimal UTF-8 bytes of a token string.
    Example: 'cat' -> '0x63 0x61 0x74'
    """
    # Remove synthetic 'Ġ' marker to show genuine UTF-8 bytes
    clean = token_str[1:] if token_str.startswith("Ġ") else token_str
    try:
        raw_bytes = clean.encode("utf-8")
        return " ".join([f"0x{b:02X}" for b in raw_bytes])
    except Exception:
        return "N/A"


def render_token_badges(tokens: List[str], token_ids: List[int]) -> str:
    """
    Renders an accessible HTML container with colored token pill badges.
    Each badge displays the token text with its token ID and hover tooltip.
    """
    if not tokens or not token_ids:
        return "<p style='color: #64748B;'>No tokens to display.</p>"

    badge_html_list = []
    palette_len = len(TOKEN_PALETTE)

    for idx, (tok, tid) in enumerate(zip(tokens, token_ids)):
        color = TOKEN_PALETTE[idx % palette_len]
        display_tok = format_token_display_string(tok)
        escaped_tok = html.escape(display_tok)
        byte_repr = get_byte_representation(tok)

        tooltip = f"Index: {idx}&#10;Token ID: {tid}&#10;Raw string: '{display_tok}'&#10;Bytes: {byte_repr}"

        badge_html = f"""
        <span title="{tooltip}" style="
            display: inline-block;
            background-color: {color['bg']};
            color: {color['text']};
            border: 1.5px solid {color['border']};
            border-radius: 8px;
            padding: 4px 10px;
            margin: 4px 4px;
            font-family: 'SF Pro Display', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, monospace;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
            transition: transform 0.15s ease-in-out;
        ">
            <span style="font-size: 11px; opacity: 0.75; margin-right: 4px; font-weight: 500;">#{idx}</span>
            <span>{escaped_tok}</span>
            <span style="
                background: {color['border']};
                color: #FFFFFF;
                font-size: 11px;
                border-radius: 4px;
                padding: 1px 5px;
                margin-left: 6px;
                font-family: monospace;
            ">{tid}</span>
        </span>
        """
        badge_html_list.append(badge_html)

    container_html = f"""
    <div style="
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px;
        line-height: 2.2;
        margin: 12px 0 20px 0;
    ">
        {''.join(badge_html_list)}
    </div>
    """
    return container_html
