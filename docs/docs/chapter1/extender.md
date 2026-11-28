## Overview

The **Extender** class is an abstract base class (ABC) that provides an extensible framework for enhancing and wrapping functions with additional capabilities. It is especially useful for automating and monitoring various operations such as metadata harvesting, messaging integration, and event logging. This class offers a standardized approach to augmenting functions with critical features like performance monitoring, audit trails, and impact analysis.

Extenders are configured on the session through `function_extender`, snapshotted when the session is planned; see [mlodaAPI configuration](../in_depth/mloda-api.md#configuration-for-mlodaapi). Beyond the basics here, see [Extender Reference](../in_depth/extenders.md).

In the following example, we will reuse the previous feature group example and demonstrate how to monitor the execution time of the **calculate_feature** function using a custom extender.

**Monitoring Execution Time**

We will create a DokuExtender class to monitor and log the time taken for the calculate_feature function of the feature group to execute.
#### 1. Define the Extender
A simple DokuExtender class:

```python
from typing import Any
import time
from mloda.steward import Extender, ExtenderHook
import logging

logger = logging.getLogger(__name__)


class DokuExtender(Extender):
    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}
    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        start = time.time()
        result = func(*args, **kwargs)
        logger.error(f"Time taken: {time.time() - start}")
        return result
```
#### 2. Run the Example with the Extender
We will now run the **mlodaAPI** call, including our custom **DokuExtender** to monitor the execution time of the **calculate_feature** function.
```python
from mloda.user import mloda
from mloda.user import DataAccessCollection

file_path = "tests/test_plugins/feature_group/src/dataset/creditcard_2023_short.csv"
data_access_collection = DataAccessCollection(files={file_path})

feature_list = ["id","V1","V2","V3"]

mloda.run_all(
    feature_list,
    compute_frameworks=["PyArrowTable"],
    data_access_collection=data_access_collection,
    function_extender={DokuExtender()}
)
```
Expected Output (Logged Execution Times)
```text
ERROR    <logger>:<module>.py:<line> Time taken: 0.00454258918762207
ERROR    <logger>:<module>.py:<line> Time taken: 0.001033782958984375
```

#### 3. Multiple extenders

When multiple extenders are provided, they are automatically chained and executed in priority order (lower values first). Each extender's `wraps()` is read once per run, so the hook set is fixed for the run; `wraps()` must return `ExtenderHook` members, otherwise the run fails at setup with a `TypeError`.

#### 4. Error handling

By default an exception raised inside an extender is **breaking**: it propagates and fails the feature calculation, just like a bug in any other code. This holds whether one extender or several are registered for a hook, so adding a second extender never changes the error semantics.

An extender that is non-critical (for example observability or telemetry) can opt out by setting `raise_on_error = False`. When such an extender fails, the error is logged as a warning and the wrapped function still runs, so a failing extender cannot break the calculation:

```python
class MetricsExtender(Extender):
    def __init__(self) -> None:
        self.raise_on_error = False  # failures log a warning instead of breaking

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        result = func(*args, **kwargs)
        record_metric(...)  # if this raises, the calculation still succeeds
        return result
```

Only the extender's own failure is caught: an exception raised by the wrapped function (or by a downstream breaking extender) always propagates, and the wrapped function is never run twice. Concrete extenders can also expose the flag as a constructor argument (for example `MetricsExtender(raise_on_error=True)`) to let callers opt back into breaking behavior.

Once the wrapped call has run, an extender's return value is discarded: it can observe or fail the calculation but not substitute a different result. An extender that never calls the wrapped function has no wrapped result to prefer, so its own return value is used instead (this is what keeps a gate's raise-to-refuse or fallback pattern below working).

A gate (an authorization or identity check that refuses a call by raising) sets `never_fall_back = True` in its class body or `__init__`:

- Its failure always propagates, whatever `raise_on_error` says, and the wrapped function never runs as a fallback.
- Gates always sort outermost on their hook, whatever their `priority` (`priority` still orders within the gate tier and within the rest; equal priorities order by the extender class's module and qualified name).
- An extender that swallows the wrapped call's exception gets it re-raised, and a gate that skips the wrapped call while another gate sits inside it raises `GateBypassError`.
- `never_fall_back`, `raise_on_run_complete`, `raise_on_error` and `priority` are sealed when mloda first builds the run's hook table (planning, including `explain()`/`diagnose()`): assigning or deleting them afterwards raises `AttributeError`, and reassigning them on the class no longer affects the sealed instance.
- An extender whose `on_run_complete` must be able to fail the run (e.g. sealing an audit log) sets `raise_on_run_complete = True` (see [Plan and run lifecycle hooks](../in_depth/extenders.md#plan-and-run-lifecycle-hooks)).
- Registry strict mode (`"strict"`, see [Plugin Registry](../in_depth/plugin_registry.md#strict-mode)) raises `EnvironmentPreconditionError` for an unregistered gate or `raise_on_run_complete` extender instead of dropping it, and drops other unregistered extenders.
- A mloda run started inside a feature group's calculation (a nested run) starts from a clean step context (no outer `HookContext.current()` or compute framework), but an outer `INPUT_DATA_LOAD` gate stays closed over it in every parallelization mode: a nested load that does not pass through a `never_fall_back` `INPUT_DATA_LOAD` extender of the nested run raises `GateBypassError`.

Extenders cannot read credentials: `read_credential` raises inside a hook (see [Runtime access versus match-time binding](../in_depth/named-data-access-handles.md#runtime-access-versus-match-time-binding)).

#### 5. Discovering Extenders

To list all available extenders and their documentation, use the `get_extender_docs()` function from `mloda.steward`.

For `HookContext` fields, extender identity under `ParallelizationMode.MULTIPROCESSING` and the plan and run lifecycle hooks, see [Extender Reference](../in_depth/extenders.md).
