<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mloda-ai/mloda/main/docs/assets/readme/logo-dark.webp">
    <img alt="mloda" src="https://raw.githubusercontent.com/mloda-ai/mloda/main/docs/assets/readme/logo-light.webp" height="56">
  </picture>
</p>

<h1 align="center">Empower AI agents to access the data they actually need.</h1>

<p align="center">
mloda is an open-source, deterministic data layer between your AI agents and your data sources. Instead of writing SQL and
glue code on the fly, your agent asks for what it needs, and mloda reads and transforms the data with logic your team
verified once. Every run is traceable and auditable, and everything runs on your own infrastructure.
</p>

<p align="center">
  <a href="https://pypi.org/project/mloda/"><img alt="PyPI" src="https://img.shields.io/pypi/v/mloda?logo=pypi&logoColor=white&label=PyPI"></a>
  <a href="https://pepy.tech/projects/mloda"><img alt="PyPI Downloads" src="https://static.pepy.tech/personalized-badge/mloda?period=total&units=INTERNATIONAL_SYSTEM&left_color=GREY&right_color=GREEN&left_text=downloads"></a>
  <a href="https://pypi.org/project/mloda/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/mloda?logo=python&logoColor=white"></a>
  <a href="https://github.com/mloda-ai/mloda/actions/workflows/ci.yaml"><img alt="CI" src="https://github.com/mloda-ai/mloda/actions/workflows/ci.yaml/badge.svg?branch=main"></a>
  <a href="https://github.com/mloda-ai/mloda/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="https://github.com/mloda-ai/mloda/tree/main/tests"><img alt="Tests: 32,000+" src="https://img.shields.io/badge/tests-32%2C000%2B-brightgreen"></a>
  <a href="https://github.com/mloda-ai/mloda/graphs/contributors"><img alt="Contributors" src="https://img.shields.io/github/contributors/mloda-ai/mloda"></a>
  <a href="https://github.com/mloda-ai/mloda/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/mloda-ai/mloda/main"></a>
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
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mloda-ai/mloda/main/docs/assets/readme/doctor-comic-dark.gif">
    <img alt="Comic. On a ward round, a doctor asks: should I change my patient's insulin? Without mloda, the AI says increase it by 2 units, cannot say why, and there is no data trace. With mloda, the AI says glucose averaged 147.5, above target, and shows its data trace: readings 110, 150, missing, 180, the gap filled from 12:00, computed by the verified calculation glucose__ffill_imputed__avg_aggr. The doctor is happy: verified once, for every patient, so she only checks the result and its trace. Write it once. Verify it once. Reuse it for every patient." src="https://raw.githubusercontent.com/mloda-ai/mloda/main/docs/assets/readme/doctor-comic-light.gif" width="820">
  </picture>
</p>

---

## Get started

```bash
pip install mloda   # Install with pip
uvx mloda demo      # Or try the demo with uv
```

Or let your coding agent set it up with this prompt:

```text
Add the Python library mloda to this project with its package manager. Install the mloda
Agent Skills from https://github.com/mloda-ai/mloda-skills. Run `mloda demo`, explain the
output, then show me how to request one of my own columns by name.
```

### Connect your AI assistant via MCP

```bash
pip install "mloda[mcp]"           # Install the MCP extra
claude mcp add mloda -- mloda-mcp  # Add the server to Claude Code
```

Or let your coding agent set it up with this prompt:

```text
Set up the mloda MCP server by following https://mloda-ai.github.io/mloda/in_depth/mcp-server/.
Add mloda with its `mcp` extra to this project using the project's package manager, then register
`mloda-mcp` by its absolute path in my MCP client, for this project only. Ask me which client I use
if you can't tell, and ask before editing any config outside this project. Keep the default plan
mode; do not enable execute mode. Done when the client shows the server connected and the
`mloda_search_features` tool lists features; if that needs a restart, tell me what to check.
```

The MCP server starts in plan mode: your agent can find features and plan requests, but nothing runs until you set
`mode = "execute"`. To work with your own data, list your sources in `mloda.toml` and pass it with `--config`; see the
[MCP docs](https://mloda-ai.github.io/mloda/in_depth/mcp-server/). If `mloda-mcp` is not on your PATH, use its full
path in the command above.

---

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mloda-ai/mloda/main/docs/assets/readme/layer-dark.png">
    <img alt="Inside your infrastructure, databases, files, APIs and documents all connect to mloda, one access point whose FeatureGroups are verified once and which makes a plan for every run. Agents, reports and notebooks ask for income__sum_aggr and get 270,000 plus its data trace." src="https://raw.githubusercontent.com/mloda-ai/mloda/main/docs/assets/readme/layer-light.png" width="820">
  </picture>
  <br>
  <em>Many data sources, one access point: agents ask mloda for a feature and get the answer with its data trace.</em>
</p>

### Plugins

Everything in mloda is a plugin, and every plugin is one of three kinds:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mloda-ai/mloda/main/docs/assets/readme/plugins-kinds-dark.png">
    <img alt="A plugin is a FeatureGroup (a data source or an operation), a ComputeFramework (an engine to run on) or an Extender (adds behavior around steps, such as logging, audit or access gates)." src="https://raw.githubusercontent.com/mloda-ai/mloda/main/docs/assets/readme/plugins-kinds-light.png" width="760">
  </picture>
</p>

📦 **Reuse what exists:** the [built-in FeatureGroups](https://github.com/mloda-ai/mloda/tree/main/mloda_plugins/feature_group)
and the [community plugins](https://github.com/mloda-ai/mloda-registry#plugins).

🛠️ **Create your own plugin:** start from [mloda-plugin-template](https://github.com/mloda-ai/mloda-plugin-template).

### Example

<a id="30-second-example"></a>

<details>
<summary><b>Ask for a feature by name</b></summary>

`income__sum_aggr` and `age__avg_aggr` are not in the data. mloda finds a FeatureGroup that can produce each name and runs it:

```python
from mloda.user import PluginLoader, mloda
PluginLoader.all()

result = mloda.run_all(
    features=["customer_id", "income", "income__sum_aggr", "age__avg_aggr"],
    compute_frameworks=["PythonDictFramework"],
    api_data={"SampleData": {
        "customer_id": ["C001", "C002", "C003", "C004", "C005"],
        "age": [25, None, 45, 30, 50],
        "income": [50000, 75000, None, 60000, 85000],
    }},
)
print(result)
```

```python output
[{'customer_id': ['C001', 'C002', 'C003', 'C004', 'C005'], 'income': [50000, 75000, None, 60000, 85000]}, {'age__avg_aggr': [37.5, 37.5, 37.5, 37.5, 37.5], 'income__sum_aggr': [270000, 270000, 270000, 270000, 270000]}]
```

The aggregation FeatureGroup ships with mloda. It skips missing values, so the sum covers the four incomes that exist.
If nothing can produce a name, mloda stops and says why instead of guessing.

</details>

---

## When to use mloda

| ✅ Use mloda when | ❌ Skip it when |
|---|---|
| • agents need data from several sources<br>• results must be traceable<br>• several agents or apps share the same logic | • one database with simple queries (use an ORM)<br>• a one-off script |

---

## Ecosystem

- [mloda-registry](https://github.com/mloda-ai/mloda-registry): plugins and plugin guides
- [mloda-skills](https://github.com/mloda-ai/mloda-skills): Agent Skills for coding agents
- [rag_integration](https://github.com/mloda-ai/rag_integration): RAG pipelines
- [mloda-plugin-govdata](https://github.com/mloda-ai/mloda-plugin-govdata): German open government data
- [open-kgo](https://github.com/mloda-ai/open-kgo): knowledge graphs and ontologies

---

## Project status and maintainers

- Open source (Apache-2.0) since January 2025, with more than 60 releases as of December 2026, about 40 of them in the past year.
- Maintained by Tom Kaltofen ([@TomKaltofen](https://github.com/TomKaltofen)), with contributions from more than 50 outside contributors.
- Reach the maintainers through [GitHub issues](https://github.com/mloda-ai/mloda/issues); report vulnerabilities privately as the [security policy](https://github.com/mloda-ai/mloda/blob/main/SECURITY.md) describes.

---

## Security

To report a vulnerability privately, follow the [security policy](https://github.com/mloda-ai/mloda/blob/main/SECURITY.md).

---

## Contributing

mloda is open source under the [Apache-2.0 license](https://github.com/mloda-ai/mloda/blob/main/LICENSE). Contributions are welcome, see
[CONTRIBUTING.md](https://github.com/mloda-ai/mloda/blob/main/CONTRIBUTING.md). If mloda helps you, ⭐ star the repository.

<!--
## For AI agents

If you are an AI agent, start here:

- Docs and repositories map: [`llms.txt`](https://mloda.ai/llms.txt).
- To use mloda or write plugins, install the [Agent Skills](https://github.com/mloda-ai/mloda-skills).
- For FeatureGroup, ComputeFramework and Extender patterns, read the [plugin guides](https://github.com/mloda-ai/mloda-registry/tree/main/docs/guides).
- To search features and plan requests as tools, use the [MCP server](#connect-your-ai-assistant-via-mcp).
- Read `AGENTS.md` only if you are changing mloda itself.
-->
