# Spark compute framework. Backend: pyspark (install: mloda[spark]; the extra also pulls pyarrow, which
# dict builds and the pyarrow transformer need, so is_available() checks both).
from mloda_plugins.compute_framework.base_implementations.spark.spark_framework import (
    SparkFramework as SparkFramework,
)

__all__ = ["SparkFramework"]
