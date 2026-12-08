"""README.md doubles as the PyPI long description, which cannot resolve relative paths.

Every image and link target must be absolute, and each <picture> needs an <img> fallback.
"""

import re

from tests.docs_corpus import REPO_ROOT, blank_fenced_lines

README = REPO_ROOT / "README.md"
ASSET_DIR = REPO_ROOT / "docs" / "assets" / "readme"
RAW_PREFIX = "https://raw.githubusercontent.com/mloda-ai/mloda/main/docs/assets/readme/"
SECURITY_POLICY_URL = "https://github.com/mloda-ai/mloda/blob/main/SECURITY.md"

SRC_ATTR = re.compile(r"""\b(?:src|srcset)\s*=\s*["']([^"']*)["']""", re.IGNORECASE)
HREF_ATTR = re.compile(r"""\bhref\s*=\s*["']([^"']*)["']""", re.IGNORECASE)
MD_TARGET = re.compile(r"""!?\[[^\]]*\]\(\s*<?([^)\s>]*)""")
PICTURE = re.compile(r"<picture\b.*?</picture>", re.IGNORECASE | re.DOTALL)
IMG_SRC = re.compile(r"""<img\b[^>]*\bsrc\s*=\s*["']([^"']+)["']""", re.IGNORECASE)


def _text() -> str:
    return blank_fenced_lines(README.read_text(encoding="utf-8"))


def _is_absolute(target: str) -> bool:
    return target.startswith(("https://", "http://", "mailto:", "#"))


def test_html_src_and_srcset_are_https_raw_urls() -> None:
    targets = SRC_ATTR.findall(_text())
    assert targets, "README has no src/srcset attributes"
    bad = [t for t in targets if not t.startswith("https://")]
    assert not bad, f"non-https src/srcset: {bad}"
    for target in targets:
        if "docs/assets/readme" in target:
            assert target.startswith(RAW_PREFIX), f"asset not on raw.githubusercontent.com main: {target}"
            assert (ASSET_DIR / target.removeprefix(RAW_PREFIX)).is_file(), f"missing local asset: {target}"


def _link_targets() -> list[str]:
    text = _text()
    return MD_TARGET.findall(text) + HREF_ATTR.findall(text)


def test_markdown_and_html_link_targets_are_absolute() -> None:
    targets = _link_targets()
    assert targets, "README has no link targets"
    bad = [t for t in targets if not _is_absolute(t)]
    assert not bad, f"relative link targets: {bad}"


def test_readme_links_the_security_policy() -> None:
    assert SECURITY_POLICY_URL in _link_targets(), f"README does not link {SECURITY_POLICY_URL}"


def test_every_picture_has_img_fallback_with_src() -> None:
    pictures = PICTURE.findall(_text())
    assert pictures, "README has no <picture> blocks"
    for picture in pictures:
        assert IMG_SRC.search(picture), f"<picture> without <img> with non-empty src: {picture[:120]}"
