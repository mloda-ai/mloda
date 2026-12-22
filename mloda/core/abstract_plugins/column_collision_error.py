"""ColumnCollisionError: two steps, or two join sides, would put one column name into one frame."""


class ColumnCollisionError(ValueError):
    """Raised when twin requests, or the two sides of a join (reason="join"), would share one column name.

    compute_framework holds the sorted framework class names, comma-separated, when the twins span several frameworks.
    """

    def __init__(
        self,
        message: str,
        *,
        feature: str = "",
        feature_group: str = "",
        option_keys: tuple[str, ...] = (),
        compute_framework: str = "",
        inputs: tuple[str, ...] = (),
        resolving_paths: tuple[tuple[str, ...], ...] = (),
        planned_names: tuple[str, ...] = (),
        reason: str = "options",
    ) -> None:
        super().__init__(message)
        self.feature = feature
        self.feature_group = feature_group
        self.option_keys = option_keys
        self.compute_framework = compute_framework
        self.inputs = inputs
        self.resolving_paths = resolving_paths
        self.planned_names = planned_names
        self.reason = reason
