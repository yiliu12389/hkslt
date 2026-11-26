"""Label normalization shared by gloss-level training scripts."""

from __future__ import annotations

import re


_CIRCLED_NUMBERS = str.maketrans({
    "①": "", "②": "", "③": "", "④": "", "⑤": "",
    "⑥": "", "⑦": "", "⑧": "", "⑨": "", "⑩": "",
})

# Dataset spelling aliases that must be resolved before duplicate-suffix
# stripping.  In qilong, ``7-11`` denotes the brand/number ``711``; treating
# its ``-11`` as an annotation suffix would incorrectly merge it with ``7``.
_CANONICAL_ALIASES = {
    "7-11": "711",
}

# ASR/OCR artifacts that are appended/interleaved in subtitle dumps.
# ``時事摘錄`` is often corrupted after ``時事摘``; a few observed OCR
# variants also misread the first character of ``摘``. Match only the label
# token (or a bracketed label), stopping before following subtitle text.
_CAPTION_DELIMITERS = r"\s，。；、：:,.!?！？()（）\[\]{}《》〈〉「」『』“”‘’\"'|/—…"
_CAPTION_LABEL_BODY = (
    r"(?:摘[^" + _CAPTION_DELIMITERS + r"]*"
    r"|(?:拍|调|調|錄|录|练|練|動|动|你|家|机|購|购|接|缘|緣|修|境|撞|痛|换|換|滴|标|標|馆|館|好|地|护|培|搞|寄|编|镜|榜|摸|腐|锁|搁|场|报|锋|擦|捷|找|追|墙|高|重|路|除|焗|桐|店|校|按|托|饰)"
    r"[^" + _CAPTION_DELIMITERS + r"]{0,4})"
)
_CAPTION_TAG = re.compile(
    # Caption tags are standalone tokens, usually inserted between subtitle
    # fragments. Require a whitespace/string-start boundary so natural text
    # such as ``今集《時事摘錄》時間差不多`` is preserved.
    r"(?<!\S)(?:時|时)事" + _CAPTION_LABEL_BODY
    + r"[》〉」』”\"']?(?:[:：]\s*|(?=$|[" + _CAPTION_DELIMITERS + r"]))"
)
_STANDALONE_CAPTION_TAG = re.compile(r"(?<!\S)(?:時|时)事(?=\s|$)")
_BROADCAST_TAG = re.compile(r"手[语語]播报人员|手[语語]播報人員|手[语語]语播报人员")
_CAPTION_SPACE = re.compile(r"\s+")


def strip_caption_artifact(text: str) -> str:
    text = _BROADCAST_TAG.sub(" ", text)
    text = _CAPTION_TAG.sub(" ", text)
    # Remove only standalone ``時事`` labels separated by spaces or at string
    # edges. Keep compounds such as ``時事評論`` and ``關註時事`` untouched.
    text = _STANDALONE_CAPTION_TAG.sub(" ", text)
    return _CAPTION_SPACE.sub(" ", text).strip()


def normalize_gloss_label(text: str) -> str:
    """Remove duplicate suffix markers from isolated-gloss labels.

    Examples:
      非洲_2 -> 非洲
      旅遊巴 ② -> 旅遊巴
      濕疹(2) -> 濕疹
      香港電台_ -> 香港電台
    """
    text = text.strip().translate(_CIRCLED_NUMBERS).strip()
    text = _CANONICAL_ALIASES.get(text, text)
    text = re.sub(r"\s*\([0-9]+\)\s*$", "", text)
    text = re.sub(r"\s*[ _-]+[0-9]+\s*$", "", text)
    text = re.sub(r"[ _-]+\s*$", "", text)
    return text.strip()


def row_text(row):
    if row.get("subtitle"):
        return strip_caption_artifact(row["subtitle"])
    for field in ("gloss", "text"):
        if row.get(field):
            return strip_caption_artifact(normalize_gloss_label(row[field]))
    raise ValueError(f"row has no text field: {row}")
