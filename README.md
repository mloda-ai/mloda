<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/logo-dark.webp">
    <img alt="mloda" src="docs/assets/readme/logo-light.webp" height="56">
  </picture>
</p>

<h1 align="center">Answers you can trace. Numbers you can trust.</h1>

<p align="center">
mloda is an open-source, deterministic data layer between your AI agents and your data. Instead of writing SQL and
glue code on the fly, your agent asks for what it needs, and mloda reads and transforms the data with logic your team
verified once. Every run is traceable and auditable, and everything runs on your own infrastructure.
</p>

<p align="center">
  <a href="https://pypi.org/project/mloda/"><img alt="PyPI" src="https://img.shields.io/pypi/v/mloda?logo=pypi&logoColor=white&label=PyPI"></a>
  <a href="https://pepy.tech/projects/mloda"><img alt="PyPI Downloads" src="https://static.pepy.tech/personalized-badge/mloda?period=total&units=INTERNATIONAL_SYSTEM&left_color=GREY&right_color=GREEN&left_text=downloads"></a>
  <a href="https://pypi.org/project/mloda/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/mloda?logo=python&logoColor=white"></a>
  <a href="https://github.com/mloda-ai/mloda/actions/workflows/ci.yaml"><img alt="CI" src="https://github.com/mloda-ai/mloda/actions/workflows/ci.yaml/badge.svg?branch=main"></a>
  <a href="https://github.com/mloda-ai/mloda/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="https://github.com/mloda-ai/mloda/tree/main/tests"><img alt="Tests: 25,000+" src="https://img.shields.io/badge/tests-25%2C000%2B-brightgreen"></a>
</p>

<p align="center">
  <a href="https://mloda.ai">Website</a> ·
  <a href="https://mloda-ai.github.io/mloda/">Docs</a> ·
  <a href="https://www.linkedin.com/company/mloda">LinkedIn</a> ·
  <a href="https://github.com/mloda-ai/mloda-skills">Agent Skills</a> ·
  <a href="https://github.com/mloda-ai/mloda-registry">Plugin registry</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/doctor-comic-dark.gif">
    <img alt="Comic. On a ward round, a doctor asks: should I change my patient's insulin? Without mloda, the AI says increase it by 2 units, cannot say why, and there is no data trace. With mloda, the AI says glucose averaged 147.5, above target, and shows its data trace: readings 110, 150, missing, 180, the gap filled from 12:00, computed by the verified calculation glucose__ffill_imputed__avg_aggr. The doctor is happy: verified once, for every patient, so she only checks the result and its trace. Write it once. Verify it once. Reuse it for every patient." src="docs/assets/readme/doctor-comic-light.gif" width="820">
  </picture>
</p>

---

## Get started

Install with pip:

```bash
pip install mloda
```

Or try the demo with [uv](https://docs.astral.sh/uv/):

```bash
uvx mloda demo
```

Or let your coding agent set it up with this prompt:

```text
Add the Python library mloda to this project with its package manager. Install the mloda
Agent Skills from https://github.com/mloda-ai/mloda-skills. Run `mloda demo`, explain the
output, then show me how to request one of my own columns by name.
```

### Connect your AI assistant (MCP)

```bash
pip install "mloda[mcp]"
```

```bash
claude mcp add mloda -- mloda-mcp
```

Or let your coding agent set it up with this prompt:

```text
Add the mloda MCP server to my AI assistant. Install it with `pip install "mloda[mcp]"` in this
project's environment, register `mloda-mcp` as an MCP server in my client (for Claude Code:
`claude mcp add mloda -- mloda-mcp`, using the absolute path of `mloda-mcp` if it is not on the
PATH), then search the mloda features to check that it works.
```

The MCP server starts in plan mode: your agent can find features and plan requests, but nothing runs until you allow
it. To work with your own data, list your sources in `mloda.toml`, see the
[MCP docs](https://mloda-ai.github.io/mloda/in_depth/mcp-server/).

---

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/layer-dark.png">
    <img alt="Inside your infrastructure, databases, files, APIs and documents feed mloda, whose FeatureGroups are verified once and which makes a plan for every run. Agents, reports and notebooks ask for glucose__ffill_imputed__avg_aggr and get 147.5 plus its data trace." src="docs/assets/readme/layer-light.png" width="820">
  </picture>
  <br>
  <em>mloda sits between your data and your agents: they ask for a feature and get the answer with its data trace.</em>
</p>

### Example

<a id="30-second-example"></a>

Ask for a feature by name. Each `__` adds a step, and a FeatureGroup runs each step:

```python
from mloda.user import PluginLoader, mloda
PluginLoader.all()

result = mloda.run_all(
    features=["glucose", "glucose__ffill_imputed", "glucose__ffill_imputed__avg_aggr"],
    compute_frameworks=["PythonDictFramework"],
    api_data={"Readings": {"glucose": [110, 150, None, 180]}},
)
print(result)
for step in result.plan:
    print(step.feature_group.__name__, step.feature_names)
```

```python output
[{'glucose': [110, 150, None, 180]}, {'glucose__ffill_imputed': [110, 150, 150, 180]}, {'glucose__ffill_imputed__avg_aggr': [147.5, 147.5, 147.5, 147.5]}]
ApiDataFG ('glucose',)
MissingValueFeatureGroup ('glucose__ffill_imputed',)
AggregatedFeatureGroup ('glucose__ffill_imputed__avg_aggr',)
```

`__ffill_imputed` fills the missing reading, `__avg_aggr` averages all four, and `result.plan` shows what ran. Both
FeatureGroups ship with mloda. If nothing can produce a name, mloda stops and says why instead of guessing.

### Plugins

Everything in mloda is a plugin, and every plugin is one of three kinds:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/plugins-kinds-dark.png">
    <img alt="A plugin is a FeatureGroup (a data source or a calculation), a ComputeFramework (an engine to run on) or an Extender (watches every step)." src="docs/assets/readme/plugins-kinds-light.png" width="760">
  </picture>
</p>

📦 **Reuse what exists:** the [built-in FeatureGroups](https://github.com/mloda-ai/mloda/tree/main/mloda_plugins/feature_group)
and the [community plugins](https://github.com/mloda-ai/mloda-registry#plugins).

🛠️ **Create your own plugin:** start from [mloda-plugin-template](https://github.com/mloda-ai/mloda-plugin-template).

---

## When to use mloda

| ✅ Use mloda when | ❌ Skip it when |
|---|---|
| • agents need data from several sources<br>• results must be traceable<br>• several agents or apps share the same logic | • one database with simple queries (use an ORM)<br>• a one-off script<br>• real-time streaming |

---

## Ecosystem

- [mloda-registry](https://github.com/mloda-ai/mloda-registry): plugins and plugin guides
- [mloda-skills](https://github.com/mloda-ai/mloda-skills): Agent Skills for coding agents
- [rag_integration](https://github.com/mloda-ai/rag_integration): RAG pipelines
- [mloda-plugin-govdata](https://github.com/mloda-ai/mloda-plugin-govdata): German open government data
- [open-kgo](https://github.com/mloda-ai/open-kgo): knowledge graphs and ontologies

---

## Contributing

mloda is open source under the [Apache-2.0 license](LICENSE). Contributions are welcome, see
[CONTRIBUTING.md](CONTRIBUTING.md). If mloda helps you, ⭐ star the repository.
