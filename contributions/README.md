# Local upstream contributions

These diffs target two different checkouts. Both are local drafts. No branch or model needs to be published to reproduce them.

| Target | Base | Patch | PR draft |
|---|---|---|---|
| [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) | 7dca319d1a34bf09476d76dbb88163508fcc9793 | [baidu-macos.patch](baidu-macos.patch) | [Baidu draft](BAIDU_PR.md) |
| [Neywa-Labs/mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) | c6a0d788bea9091ca30579c5a23584ddfcd62746, open [PR #2868](https://github.com/Neywa-Labs/mlx-vlm/pull/2868) | [mlx-vlm-unlimited-svg.patch](mlx-vlm-unlimited-svg.patch) | [MLX-VLM draft](MLX_VLM_PR.md) |

Run `git apply --check /absolute/path/to/the.patch` inside a clean checkout at the listed SHA, then `git apply /absolute/path/to/the.patch`. The second change builds on #2868's prompt fix and bounded SAM attention. Its base must be reconciled with the maintainer before a public submission. MLX-VLM's older Blaizzy URL redirects to Neywa-Labs.

## Reproduce the upstream entry points

From a fresh source checkout, first follow the project README to create the two inference environments and download the pinned official checkpoint. Then set up both patched trees and a third, isolated environment for MLX-VLM.

```sh
git clone https://github.com/baidu/Unlimited-SVG.git upstream/Unlimited-SVG
git -C upstream/Unlimited-SVG checkout 7dca319d1a34bf09476d76dbb88163508fcc9793
git -C upstream/Unlimited-SVG apply "$PWD/contributions/baidu-macos.patch"
git clone https://github.com/Neywa-Labs/mlx-vlm.git upstream/mlx-vlm-pr2868
git -C upstream/mlx-vlm-pr2868 fetch origin refs/pull/2868/head
git -C upstream/mlx-vlm-pr2868 checkout c6a0d788bea9091ca30579c5a23584ddfcd62746
git -C upstream/mlx-vlm-pr2868 apply "$PWD/contributions/mlx-vlm-unlimited-svg.patch"
uv venv --python 3.11 .venv-vlm
uv pip install --python .venv-vlm/bin/python -e upstream/mlx-vlm-pr2868 pytest
.venv-native/bin/python scripts/validation.py contributions
```

Both inference calls take the original 2048 geometry input. The check records the generated SVGs, actual rasterizations and validation measurements under runs/upstream/.

Both patches passed git apply --check on clean worktrees. The final MLX-VLM patch passed 12 selected upstream tests. The two public inference entry points both produced valid, rendered SVGs. [Measured upstream entry points](../benchmarks/research/upstream_validation.json)
