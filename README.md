# marl-lab

A JAX-first, plugin-based multi-agent reinforcement learning project. The core
contracts have no filesystem, network, logging, or rendering dependencies;
I/O belongs in `infra/` and interactive tools belong in `visualizer/`.

## Setup

```bash
uv sync --extra train --extra visual --extra analysis
uv run python -m marl_lab.scripts.train --help
```

Install `--extra tracking` to enable the optional WandB integration. The
initial `tag_arena` implementation is a small pure-JAX example environment;
algorithm and application modules provide explicit extension points.

## Layout

- `core/`: spaces, shared types, protocols, and plugin registries.
- `envs/`: pure JAX environments and composable wrappers.
- `networks/`, `algos/`: reusable model components and algorithm plugins.
- `app/`: train, evaluation, and benchmark use cases.
- `infra/`: configuration composition and persistence adapters.
- `visualizer/`: optional replay viewer.
- `configs/`, `scripts/`: experiment presets and command-line entry points.
