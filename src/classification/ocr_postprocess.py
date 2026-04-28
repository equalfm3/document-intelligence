"""OCR error correction and text normalization."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from typing import Optional


# Common OCR character substitution errors
CHAR_SUBSTITUTIONS: dict[str, str] = {
    "0": "O", "O": "0",
    "1": "l", "l": "1",
    "I": "1", "1": "I",
    "5": "S", "S": "5",
    "8": "B", "B": "8",
    "6": "G", "G": "6",
    "2": "Z", "Z": "2",
    "rn": "m",
    "cl": "d",
    "vv": "w",
}

# Common OCR word-level errors
WORD_CORRECTIONS: dict[str, str] = {
    "lnvoice": "Invoice",
    "Arnount": "Amount",
    "Narne": "Name",
    "Aclclress": "Address",
    "Dote": "Date",
    "Totol": "Total",
    "Nurnber": "Number",
    "Cornpany": "Company",
    "Payrnent": "Payment",
    "Arnount": "Amount",
}


@dataclass
class CorrectionRecord:
    """Record of a single correction made during post-processing."""

    original: str
    corrected: str
    correction_type: str
    position: int = 0


@dataclass
class PostProcessResult:
    """Result of OCR post-processing."""

    original_text: str
    corrected_text: str
    corrections: list[CorrectionRecord] = field(default_factory=list)
    confidence_boost: float = 0.0

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "original_text": self.original_text,
            "corrected_text": self.corrected_text,
            "num_corrections": len(self.corrections),
            "corrections": [
                {
                    "original": c.original,
                    "corrected": c.corrected,
                    "type": c.correction_type,
                    "position": c.position,
                }
                for c in self.corrections
            ],
            "confidence_boost": round(self.confidence_boost, 4),
        }


class OCRPostProcessor:
    """Post-process and correct OCR output."""

    def __init__(self, custom_dictionary: Optional[dict[str, str]] = None, enable_format_normalization: bool = True, min_word_length: int = 3) -> None:
        self.word_corrections = dict(WORD_CORRECTIONS)
        if custom_dictionary:
            self.word_corrections.update(custom_dictionary)
        self.enable_format_normalization = enable_format_normalization
        self.min_word_length = min_word_length

    def process(self, text: str) -> PostProcessResult:
        """Apply all post-processing corrections to OCR text."""
        corrections: list[CorrectionRecord] = []
        current = text

        current, ws_corrections = self._normalize_whitespace(current)
        corrections.extend(ws_corrections)

        current, word_corrections = self._correct_words(current)
        corrections.extend(word_corrections)

        current, char_corrections = self._fix_char_substitutions(current)
        corrections.extend(char_corrections)

        if self.enable_format_normalization:
            current, fmt_corrections = self._normalize_formats(current)
            corrections.extend(fmt_corrections)

        current = self._clean_artifacts(current)
        boost = min(len(corrections) * 0.02, 0.15)

        return PostProcessResult(
            original_text=text,
            corrected_text=current,
            corrections=corrections,
            confidence_boost=boost,
        )

    def _normalize_whitespace(self, text: str) -> tuple[str, list[CorrectionRecord]]:
        """Normalize whitespace: collapse multiple spaces, fix line breaks."""
        corrections: list[CorrectionRecord] = []
        result = re.sub(r"[ \t]+", " ", text)
        if result != text:
            corrections.append(CorrectionRecord(
                original="<multiple spaces>",
                corrected="<single space>",
                correction_type="whitespace",
            ))
        result = re.sub(r"\n{3,}", "\n\n", result)
        result = re.sub(r"(\S)-\n(\S)", r"\1\2", result)
        if result != text and not corrections:
            corrections.append(CorrectionRecord(
                original="<hyphenated line break>",
                corrected="<joined>",
                correction_type="whitespace",
            ))
        return result, corrections

    def _correct_words(self, text: str) -> tuple[str, list[CorrectionRecord]]:
        """Apply word-level corrections from the dictionary."""
        corrections: list[CorrectionRecord] = []
        words = text.split()
        corrected_words: list[str] = []

        for i, word in enumerate(words):
            clean = word.strip(".,;:!?()[]{}\"'")
            if clean in self.word_corrections:
                replacement = self.word_corrections[clean]
                new_word = word.replace(clean, replacement)
                corrected_words.append(new_word)
                corrections.append(CorrectionRecord(
                    original=clean,
                    corrected=replacement,
                    correction_type="word_correction",
                    position=i,
                ))
            else:
                corrected_words.append(word)

        return " ".join(corrected_words), corrections

    def _fix_char_substitutions(self, text: str) -> tuple[str, list[CorrectionRecord]]:
        """Fix common character substitution errors in context."""
        corrections: list[CorrectionRecord] = []
        result = text

        # Fix 'rn' -> 'm' in common words
        rn_pattern = re.compile(r"\b(\w*)rn(\w*)\b")
        for match in rn_pattern.finditer(result):
            word = match.group()
            fixed = word.replace("rn", "m", 1)
            if self._is_likely_word(fixed) and not self._is_likely_word(word):
                result = result[:match.start()] + fixed + result[match.end():]
                corrections.append(CorrectionRecord(
                    original=word, corrected=fixed,
                    correction_type="char_substitution",
                    position=match.start(),
                ))

        # Fix '0' vs 'O' based on context
        result, zero_o_fixes = self._fix_zero_o_confusion(result)
        corrections.extend(zero_o_fixes)

        return result, corrections

    def _fix_zero_o_confusion(self, text: str) -> tuple[str, list[CorrectionRecord]]:
        """Fix 0/O confusion based on surrounding context."""
        corrections: list[CorrectionRecord] = []
        chars = list(text)

        for i, ch in enumerate(chars):
            if ch == "O" and self._in_numeric_context(text, i):
                chars[i] = "0"
                corrections.append(CorrectionRecord(
                    original="O", corrected="0",
                    correction_type="zero_o_fix",
                    position=i,
                ))
            elif ch == "0" and self._in_alpha_context(text, i):
                chars[i] = "O"
                corrections.append(CorrectionRecord(
                    original="0", corrected="O",
                    correction_type="zero_o_fix",
                    position=i,
                ))

        return "".join(chars), corrections

    @staticmethod
    def _in_numeric_context(text: str, pos: int) -> bool:
        """Check if position is surrounded by digits."""
        before = text[pos - 1] if pos > 0 else " "
        after = text[pos + 1] if pos < len(text) - 1 else " "
        return before.isdigit() and after.isdigit()

    @staticmethod
    def _in_alpha_context(text: str, pos: int) -> bool:
        """Check if position is surrounded by letters."""
        before = text[pos - 1] if pos > 0 else " "
        after = text[pos + 1] if pos < len(text) - 1 else " "
        return before.isalpha() and after.isalpha()

    def _normalize_formats(self, text: str) -> tuple[str, list[CorrectionRecord]]:
        """Normalize date, currency, and number formats."""
        corrections: list[CorrectionRecord] = []
        result = text

        # Normalize currency: $ 1,234.56 -> $1,234.56
        currency_pattern = re.compile(r"\$\s+(\d)")
        for match in currency_pattern.finditer(result):
            original = match.group()
            fixed = "$" + match.group(1)
            result = result.replace(original, fixed, 1)
            corrections.append(CorrectionRecord(
                original=original, corrected=fixed,
                correction_type="format_normalization",
            ))

        # Normalize phone numbers with OCR artifacts
        phone_pattern = re.compile(r"(\d{3})\s*[-\.]\s*(\d{3})\s*[-\.]\s*(\d{4})")
        for match in phone_pattern.finditer(result):
            original = match.group()
            fixed = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
            if original != fixed:
                result = result.replace(original, fixed, 1)
                corrections.append(CorrectionRecord(
                    original=original, corrected=fixed,
                    correction_type="format_normalization",
                ))

        return result, corrections

    @staticmethod
    def _clean_artifacts(text: str) -> str:
        """Remove common OCR artifacts like stray punctuation and noise."""
        text = re.sub(r"[|]{2,}", "", text)
        text = re.sub(r"[~`]{2,}", "", text)
        text = re.sub(r"\s+([.,;:!?])", r"\1", text)
        return text.strip()

    @staticmethod
    def _is_likely_word(word: str) -> bool:
        """Heuristic check if a string looks like a real English word."""
        if len(word) < 2:
            return False
        vowels = set("aeiouAEIOU")
        has_vowel = any(c in vowels for c in word)
        consonant_run = max(
            (len(m.group()) for m in re.finditer(r"[^aeiouAEIOU\s]+", word)),
            default=0,
        )
        return has_vowel and consonant_run < 5


def main() -> None:
    """CLI entrypoint for OCR post-processing."""
    parser = argparse.ArgumentParser(description="Post-process OCR output")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    if args.input.endswith(".json"):
        with open(args.input) as f:
            text = json.load(f).get("text", "")
    else:
        with open(args.input) as f:
            text = f.read()
    processor = OCRPostProcessor()
    result = processor.process(text)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
    else:
        print(result.corrected_text)
        print(f"\n{len(result.corrections)} corrections applied")


if __name__ == "__main__":
    main()
