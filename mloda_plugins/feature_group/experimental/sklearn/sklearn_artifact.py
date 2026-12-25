"""
Artifact for storing fitted scikit-learn transformers and estimators.
"""

import hashlib
import json
import base64
import logging
import os
import stat
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

from mloda.core.abstract_plugins.components.utils import contained_raise_reason
from mloda.provider import BaseArtifact
from mloda.provider import FeatureSet
from mloda.provider import property_spec

logger = logging.getLogger(__name__)

_FILE_PREFIX = "sklearn_artifact_"
_FILE_SUFFIX = ".joblib"
# The temp file is ".{name}.{32 hex}.tmp", and it has to fit in a 255 byte file name.
_MAX_KEY_PART = 255 - len(".") - len(_FILE_PREFIX) - len(_FILE_SUFFIX) - len(".") - 32 - len(".tmp")
# quote() writes "%" only before two hex digits, so a key part starting with "%h" is always a hashed one.
_HASHED_MARK = "%h"
_HASHED_KEY = "artifact_key"
_HASHED_DATA = "artifact"


def _key_part(artifact_key: str) -> str:
    """File name part of a key: percent-encoded so that every key is a safe and distinct name, hashed when too long."""
    encoded = quote(artifact_key, safe="")
    if len(encoded) <= _MAX_KEY_PART:
        return encoded
    return _HASHED_MARK + hashlib.sha256(artifact_key.encode("utf-8")).hexdigest()


def default_storage_dir() -> Path:
    """Private per-user cache dir for sklearn artifacts."""
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    base = Path(xdg) if os.path.isabs(xdg) else Path.home() / ".cache"
    return base / "mloda" / "sklearn_artifacts"


class SklearnArtifact(BaseArtifact):
    """
    Artifact for storing fitted scikit-learn transformers and estimators.

    This artifact stores fitted scikit-learn objects using joblib serialization,
    allowing for efficient persistence and reuse of trained models and transformers.

    The artifact contains:
    - fitted_transformer: The fitted scikit-learn object
    - feature_names: Names of input features used during fitting
    - training_metadata: Information about the training process

    This class also provides helper methods for managing multiple artifacts
    in sklearn feature groups (encoding, scaling, pipeline).
    """

    ARTIFACT_STORAGE_PATH = "artifact_storage_path"
    ARTIFACT_STORAGE_PATH_SPEC = property_spec(
        "Filesystem directory for persisting fitted sklearn artifacts; owned by SklearnArtifact, exposed by each sklearn feature group. Defaults to a private per-user cache dir ($XDG_CACHE_HOME or ~/.cache); set it where HOME is not writable. An explicit dir must be trusted and not shared, since every sklearn_artifact_*.joblib in it is loaded.",
        default=None,
    )

    @classmethod
    def _serialize_artifact(cls, artifact: dict[str, Any]) -> str:
        """
        Serialize the artifact to a JSON string.

        Args:
            artifact: The artifact to serialize

        Returns:
            A JSON string representation of the artifact
        """
        try:
            import joblib
        except ImportError:
            raise ImportError("joblib is required for SklearnArtifact. Install with: pip install joblib")

        # Create a copy of the artifact
        serializable_artifact = {}

        # Serialize each component of the artifact
        for key, value in artifact.items():
            if key == "fitted_transformer":
                # Use joblib to serialize the fitted transformer
                import io

                buffer = io.BytesIO()
                joblib.dump(value, buffer)
                serializable_artifact[key] = base64.b64encode(buffer.getvalue()).decode("utf-8")
            elif key == "feature_names":
                # Convert list to JSON
                serializable_artifact[key] = json.dumps(value)
            elif key == "training_timestamp":
                # Convert timestamp to string
                serializable_artifact[key] = str(value)
            else:
                # Keep other values as is
                serializable_artifact[key] = value

        # Convert the entire artifact to a JSON string
        return json.dumps(serializable_artifact)

    @classmethod
    def _deserialize_artifact(cls, serialized_artifact: str) -> dict[str, Any]:
        """
        Deserialize the artifact from a JSON string.

        Args:
            serialized_artifact: The JSON string to deserialize

        Returns:
            The deserialized artifact
        """
        try:
            import joblib
        except ImportError:
            raise ImportError("joblib is required for SklearnArtifact. Install with: pip install joblib")

        # Parse the JSON string
        serializable_artifact = json.loads(serialized_artifact)

        # Create a new artifact
        artifact = {}

        # Deserialize each component of the artifact
        for key, value in serializable_artifact.items():
            if key == "fitted_transformer":
                # Use joblib to deserialize the fitted transformer
                import io

                buffer = io.BytesIO(base64.b64decode(value))
                artifact[key] = joblib.load(buffer)
            elif key == "feature_names":
                # Parse JSON list
                artifact[key] = json.loads(value)
            elif key == "training_timestamp":
                # Keep timestamp as string for now
                artifact[key] = value
            else:
                # Keep other values as is
                artifact[key] = value

        return artifact

    @classmethod
    def custom_saver(cls, features: FeatureSet, artifact: Any) -> Any | None:
        """
        Save sklearn artifacts to file(s).

        Args:
            features: The feature set
            artifact: Dictionary of {artifact_key: artifact_data} where each artifact_data
                     contains fitted_transformer, feature_name, encoder_type, etc.

        Returns:
            Dictionary of {artifact_key: file_path} where artifacts were saved
        """
        try:
            import joblib
        except ImportError:
            raise ImportError("joblib is required for SklearnArtifact. Install with: pip install joblib")

        if not isinstance(artifact, dict):
            raise ValueError(f"Expected artifact to be a dictionary, got {type(artifact)}")

        final_paths = {key: cls._get_artifact_file_path_for_key(features, key) for key in artifact}
        temp_paths = {key: path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp") for key, path in final_paths.items()}

        try:
            for key, artifact_data in artifact.items():
                # A hashed file name cannot be read back as the key, so the file holds the key.
                if final_paths[key].name.startswith(_FILE_PREFIX + _HASHED_MARK):
                    artifact_data = {_HASHED_KEY: key, _HASHED_DATA: artifact_data}
                joblib.dump(artifact_data, temp_paths[key])
            # Each file is replaced atomically; the set of keys is not.
            for key, temp_path in temp_paths.items():
                os.replace(temp_path, final_paths[key])
        finally:
            for temp_path in temp_paths.values():
                temp_path.unlink(missing_ok=True)

        return {key: str(path) for key, path in final_paths.items()}

    @classmethod
    def _storage_dir(cls, features: FeatureSet, create: bool) -> Path:
        """Resolve the storage dir; the default dir must be private to the current user."""
        options = cls.get_singular_option_from_options(features)
        storage_path = options.get(cls.ARTIFACT_STORAGE_PATH) if options else None

        if storage_path is not None:
            explicit_dir = Path(storage_path)
            if create:
                explicit_dir.mkdir(parents=True, exist_ok=True)
            return explicit_dir

        storage_dir = default_storage_dir()
        if create:
            storage_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        # POSIX only: Windows guards the per-user profile with ACLs.
        if os.name == "posix" and storage_dir.exists():
            dir_stat = storage_dir.stat()
            if dir_stat.st_uid != os.geteuid() or stat.S_IMODE(dir_stat.st_mode) & 0o077:
                raise PermissionError(
                    f"Default sklearn artifact dir {storage_dir} must be owned by the current user and not shared; "
                    "fix its permissions or set artifact_storage_path"
                )
        return storage_dir

    @classmethod
    def _get_artifact_file_path_for_key(cls, features: FeatureSet, artifact_key: str) -> Path:
        """
        Generate a file path for storing a specific artifact by key.

        Args:
            features: The feature set
            artifact_key: The specific artifact key (e.g., "onehot_encoded__category")

        Returns:
            Path object for the artifact file
        """
        return cls._storage_dir(features, create=True) / f"{_FILE_PREFIX}{_key_part(artifact_key)}{_FILE_SUFFIX}"

    @classmethod
    def custom_loader(cls, features: FeatureSet) -> Any | None:
        """
        Load sklearn artifacts from file(s).

        Args:
            features: The feature set

        Returns:
            Dictionary of {artifact_key: artifact_data} containing all available artifacts
        """
        try:
            import joblib
        except ImportError:
            raise ImportError("joblib is required for SklearnArtifact. Install with: pip install joblib")

        storage_dir = cls._storage_dir(features, create=False)
        if not storage_dir.exists():
            return None

        # Find all sklearn artifact files
        pattern = f"{_FILE_PREFIX}*{_FILE_SUFFIX}"
        loaded_artifacts = {}

        for file_path in storage_dir.glob(pattern):
            try:
                # Extract artifact key from filename
                filename = file_path.stem  # Remove .joblib extension
                # Format: sklearn_artifact_{key part}, see _key_part
                if filename.startswith(_FILE_PREFIX):
                    key_part = filename[len(_FILE_PREFIX) :]
                    artifact_data = joblib.load(file_path)
                    if key_part.startswith(_HASHED_MARK):
                        artifact_key = artifact_data[_HASHED_KEY]
                        if _key_part(artifact_key) != key_part:
                            raise ValueError(f"the key {artifact_key!r} in the file does not match its name")
                        artifact_data = artifact_data[_HASHED_DATA]
                    else:
                        artifact_key = unquote(key_part)
                    loaded_artifacts[artifact_key] = artifact_data

            except Exception as e:
                # The reason as text, not the exception: an object in LogRecord.args pins its traceback,
                # so a retained record would hold the frames of the failed load.
                logger.warning("Failed to load artifact from %s: %s", file_path, contained_raise_reason(e))
                continue

        if loaded_artifacts:
            return loaded_artifacts
        else:
            return None

    @classmethod
    def load_sklearn_artifact(cls, features: FeatureSet, artifact_key: str) -> dict[str, Any] | None:
        """
        Helper method to load a specific sklearn artifact by key.

        Args:
            features: The feature set
            artifact_key: The specific artifact key to load

        Returns:
            The artifact data if found, None otherwise
        """
        if features.artifact_to_load is not None:
            artifacts = cls.custom_loader(features)
            if artifacts and artifact_key in artifacts:
                return artifacts[artifact_key]  # type: ignore
            # If artifact_to_load is true but we can't find the specific key, that's an error
            available_keys = list(artifacts.keys()) if artifacts else []
            raise ValueError(f"Artifact not found for key '{artifact_key}'. Available artifacts: {available_keys}")
        return None

    @classmethod
    def save_sklearn_artifact(cls, features: FeatureSet, artifact_key: str, artifact_data: dict[str, Any]) -> None:
        """
        Helper method to save a sklearn artifact with the proper multiple artifact format.

        Args:
            features: The feature set
            artifact_key: The unique key for this artifact
            artifact_data: The artifact data to save
        """
        if features.artifact_to_save is not None:
            # Support multiple artifacts by using a dictionary
            if not isinstance(features.save_artifact, dict):
                features.save_artifact = {}
            features.save_artifact[artifact_key] = artifact_data
