# Spark compute framework. Backend: pyspark (install: mloda[spark]; the extra also pulls pyarrow, which
# is needed by the pyarrow transformer and dict builds, so is_available() checks pyspark alone).
from mloda_plugins.compute_framework.base_implementations.spark.spark_framework import (
    SparkFramework as SparkFramework,
)

__all__ = ["SparkFramework"]
