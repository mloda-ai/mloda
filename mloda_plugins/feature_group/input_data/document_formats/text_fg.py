from typing import Any, ClassVar

from mloda.core.abstract_plugins.components.input_data.claim_route import SourceMatch
from mloda.core.abstract_plugins.components.input_data.read_document_fg import FILE_TYPE_SUFFIX, SOURCE_SUFFIX
from mloda.provider import PropertySpec, ReadDocumentFG
from mloda.user import Options
from mloda_plugins.feature_group.input_data.file_suffixes import TEXT_SUFFIXES, PY_SUFFIXES

TEXT_LINES_OPTION = "text_lines"


class TextFG(ReadDocumentFG):
    PROPERTY_MAPPING: ClassVar[dict[str, PropertySpec]] = {
        TEXT_LINES_OPTION: PropertySpec(
            "When true, return one row per non-blank line instead of the whole text in one row.",
            default=False,
            context=True,
        ),
    }

    @classmethod
    def suffixes(cls) -> tuple[str, ...]:
        return TEXT_SUFFIXES

    @classmethod
    def _non_blank_lines(cls, path: str) -> list[str]:
        return [line for line in cls.read_text(path).splitlines() if line.strip()]

    @classmethod
    def count_rows(cls, match: SourceMatch, compute_framework: Any, *, options: Options | None = None) -> int | None:
        if options is not None and cls.read_option(TEXT_LINES_OPTION, options) is True:
            return len(cls._non_blank_lines(match.access))
        return super().count_rows(match, compute_framework, options=options)

    @classmethod
    def load_neutral(cls, match: SourceMatch, features: Any) -> Any:
        if features.options is None or cls.read_option(TEXT_LINES_OPTION, features.options) is not True:
            return super().load_neutral(match, features)
        lines = cls._non_blank_lines(match.access)
        out: dict[str, list[str]] = {}
        for name in sorted(features.get_all_names()):
            if name.endswith(SOURCE_SUFFIX):
                out[name] = [match.access] * len(lines)
            elif name.endswith(FILE_TYPE_SUFFIX):
                out[name] = [cls.file_type(match.access)] * len(lines)
            else:
                out[name] = list(lines)
        return out


class PyFG(ReadDocumentFG):
    @classmethod
    def suffixes(cls) -> tuple[str, ...]:
        return PY_SUFFIXES
