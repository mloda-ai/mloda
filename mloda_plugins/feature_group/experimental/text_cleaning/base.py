"""
Base implementation for text cleaning feature groups.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mloda.provider import FeatureChainParser, OperationFeatureGroup
from mloda.user import Feature
from mloda.provider import (
    FeatureChainParserMixin,
)
from mloda.provider import FeatureSet
from mloda.provider import DefaultOptionKeys
from mloda.provider import PropertySpec


class TextCleaningFeatureGroup(FeatureChainParserMixin, OperationFeatureGroup):
    """
    Base class for all text cleaning feature groups.

    Text cleaning feature groups provide operations for preprocessing and cleaning text data.
    They allow you to apply multiple cleaning operations in sequence to prepare text for
    further analysis or machine learning tasks.

    Reference contract: null and NaN become an empty string before the operations run.

    ## Feature Naming Convention

    Text cleaning features follow this naming pattern:
    `{in_features}__cleaned_text`

    The source feature comes first, followed by the cleaning operation.
    Note the double underscore separating the source feature from the operation.

    Examples:
    - `review__cleaned_text`: Apply text cleaning operations to the "review" feature
    - `description__cleaned_text`: Apply text cleaning operations to the "description" feature

    ## Configuration-Based Creation

    TextCleaningFeatureGroup supports configuration-based. This allows features to be created
    from options rather than explicit feature names.

    To create a text cleaning feature using configuration:

    ```python
    feature = Feature(
        "PlaceHolder",  # Placeholder name, will be replaced
        Options({
            TextCleaningFeatureGroup.CLEANING_OPERATIONS: ("normalize", "remove_stopwords", "remove_punctuation"),
            DefaultOptionKeys.in_features: "review"
        })
    )

    # The Engine will automatically parse this into a feature with name "review__cleaned_text"
    ```

    ## Supported Cleaning Operations

    - `normalize`: Convert text to lowercase and remove accents
    - `remove_stopwords`: Remove common stopwords
    - `remove_punctuation`: Remove punctuation marks
    - `remove_special_chars`: Remove special characters
    - `normalize_whitespace`: Normalize whitespace
    - `remove_urls`: Remove URLs and email addresses

    ## Requirements
    - The input data must contain the source feature to be used for text cleaning
    - The source feature must contain text data
    """

    CONTRACT_VERSION = 1

    # Option key for the list of operations
    CLEANING_OPERATIONS = "cleaning_operations"

    # Define supported cleaning operations with their descriptions
    SUPPORTED_OPERATIONS = {
        "normalize": "Convert text to lowercase and remove accents",
        "remove_stopwords": "Remove common stopwords",
        "remove_punctuation": "Remove punctuation marks",
        "remove_special_chars": "Remove special characters",
        "normalize_whitespace": "Normalize whitespace",
        "remove_urls": "Remove URLs and email addresses",
    }

    NLTK_MISSING_MESSAGE = (
        "nltk is required for the remove_stopwords operation. Install with: pip install 'mloda[text_cleaning]'"
    )

    # Define prefix pattern
    PREFIX_PATTERN = r".*__cleaned_text$"

    # The cleaning operations come from options, so the pattern is recognition-only and binds
    # nothing from the name (#772).
    RECOGNITION_ONLY_PATTERN = True

    # In-feature configuration for FeatureChainParserMixin
    MIN_IN_FEATURES = 1
    MAX_IN_FEATURES = 1

    # Property mapping for configuration-based features
    PROPERTY_MAPPING = {
        CLEANING_OPERATIONS: PropertySpec(
            "Sequence of text cleaning operations to apply",
            allowed_values=SUPPORTED_OPERATIONS,
            context=True,
            strict_validation=True,
            # The option is a sequence of operations; core unpacks it, so this judges ONE operation.
            element_validator=lambda op: op in TextCleaningFeatureGroup.SUPPORTED_OPERATIONS,
        ),
        DefaultOptionKeys.in_features: PropertySpec(
            "Source feature to apply text cleaning operations to",
            context=True,
            strict_validation=False,
        ),
    }

    @classmethod
    def _extract_operations_and_source_feature(cls, feature: Feature) -> tuple[list[Any], str]:
        """
        Extract cleaning operations and source feature name from a feature.

        Tries string-based parsing first, falls back to configuration-based approach.

        Args:
            feature: The feature to extract parameters from

        Returns:
            Tuple of (operations_list, source_feature_name)

        Raises:
            ValueError: If parameters cannot be extracted
        """
        return cls._extract_operation_and_source_feature(feature, cls._extract_cleaning_operations, "operations")

    @classmethod
    def _extract_cleaning_operations(cls, feature: Feature) -> list[Any] | None:
        """Cleaning operations from feature options (both paths), or None when absent."""
        operations = feature.options.get(cls.CLEANING_OPERATIONS)
        return FeatureChainParser._unpack_property_value(operations) if operations is not None else None

    @staticmethod
    def _load_english_stopwords(nltk: Any) -> set[str]:
        """Use the local English corpus, downloading only when it is missing."""
        try:
            return set(nltk.corpus.stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
        try:
            return set(nltk.corpus.stopwords.words("english"))
        except LookupError as error:
            raise LookupError(
                "The NLTK English stopword list is missing and could not be downloaded. "
                "Install with: python -m nltk.downloader stopwords"
            ) from error

    @classmethod
    def clean(
        cls,
        data: Any,
        features: FeatureSet,
        *,
        source_text: Callable[[Any, str], Any],
        apply: Callable[[Any, Any, str], Any],
        add_column: Callable[[Any, str, Any], Any],
    ) -> Any:
        """Shared loop: validate the operations, clean in sequence, add the result."""
        for feature in features.get_sorted_features():
            operations, source_feature = cls._extract_operations_and_source_feature(feature)

            for operation in operations:
                if operation not in cls.SUPPORTED_OPERATIONS:
                    raise ValueError(
                        f"Unsupported cleaning operation: {operation}. "
                        f"Supported operations: {', '.join(cls.SUPPORTED_OPERATIONS.keys())}"
                    )

            result = source_text(data, source_feature)
            for operation in operations:
                result = apply(data, result, operation)

            data = add_column(data, feature.name, result)

        return data
