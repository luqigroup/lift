<h1 align="center">A lift for input-convex neural net training</h1>

`lift` trains an input-convex neural network (ICNN) whose non-negative weights are the output of a hypernetwork that
reads the mini-batch. A weight near zero then moves more than when it is stored and obtained through softplus. After
training, the hypernetwork is evaluated once and discarded, and what remains is an ICNN of the original size.

<p align="center">
  <img src="docs/figures/overview.png" width="100%"><br>
  <em>Density estimation in one dimension and on tabular data: the lift against projected gradient descent and softplus.</em>
</p>

## Installation

```bash
git clone https://github.com/luqigroup/lift
cd lift/
pip install -e .
```

## Usage

```python
import torch
from lift import ICNN, Lift, fully_connected

x = 4 * torch.rand(4096, 2) - 2
y = x.abs().sum(1, keepdim=True)                       # a convex function

model = Lift(ICNN(input_size=2, hidden_size=32), fully_connected(2, (64, 64, 96)), size=96)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
for _ in range(1000):
    batch = torch.randint(len(x), (256,))
    loss = (model(x[batch]) - y[batch]).square().mean()    # the weights are computed from x[batch]
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

icnn = model.trained_network(x)                        # an ICNN with stored weights, convex in its input
```

A module of your own can take the place of `ICNN` when its attribute `nonnegative` lists the names of the weights that
must be non-negative.

## Examples

Each script reads its config in `configs/`, trains the methods named there, and draws the figures of
[the paper](https://arxiv.org/abs/2605.24274) under `plots/`:

```bash
python scripts/densities.py --phase train
python scripts/densities.py --phase visualization      # draws from the records, without training
```

| Script | Paper | Task | Data |
|---|---|---|---|
| `densities.py` | Section 6.1, Figures 2, 3, 7 and 8 | four one-dimensional densities | none |
| `tabular.py` | Section 6.1, Figure 2 | densities on POWER, HEPMASS and MiniBooNE | 3.5 GB, with `--phase data` |
| `flows.py` | Section 6.1, Figures 2 and 9 | convex potential flows | none |
| `source_inversion.py` | Section 6.2, Figures 4 and 10 | the posterior of a source inversion | none |
| `transport_map.py` | Section 6.2, Figures 4 and 11 | a transport map for a Darcy flow | 49 MB |
| `regularizer.py` | Section 6.3, Figures 5 and 12 | a convex regularizer for inpainting | 52 MB |
| `classification.py` | Section 6.4, Figures 6 and 12 | CIFAR-10 | 170 MB |
| `cost.py` | Appendix D, Table 1 | time and memory of an iteration | none |

The data are downloaded on first use. Any config field can be overridden on the command line, for example
`--methods lift --seeds 0`, or `--gpu_id -1` for the CPU, except in `cost.py`. The methods are `lift`, `softplus`
(direct softplus) and `pgd` (projected gradient descent). Some scripts have further methods or commands, given at the
top of the script, and `source_inversion.py` draws its images after `--phase evaluation`. A run that is on disk is not
repeated: remove its record under `data/checkpoints/` after changing the settings of a data set at the top of
`tabular.py`.

## Lean proofs

The mathematical statements of the paper are proved in Lean 4 with Mathlib;
[formal/README.md](formal/README.md) maps them to the theorems.

## Tests

```bash
pip install -e ".[test]"
pytest tests/
```

## Questions

Please contact alisk@ucf.edu for questions.
