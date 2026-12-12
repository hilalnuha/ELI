# ELI: Evaluation Leverage Index

Python code for the paper **"ELI: Evaluation Leverage Index"** by Hilal Hudan Nuha, Ghifari Ramadhika Permana and Ayu Qatrunnada Istiqfarri (School of Computing, Telkom University, Bandung, Indonesia).

ELI measures how many random samples each evaluation of a metaheuristic is worth:

```
ELI = log10( M * ln2 / ((k + 1) * t) )
```

- `M` = size of a uniform random reference sample of the search domain
- `k` = number of reference points better than the algorithm's best value
- `t` = number of evaluations used

ELI = 0 means no better than random search; ELI = 2 means each evaluation is worth 100 random samples.

## Usage

```
pip install numpy
python eli_simulation.py
```

Example output (Rastrigin, D = 10, t = 500):

```
RS: best=93.38  k=1439  ELI=-0.02  p=0.513
PSO: best=60.99  k=8  ELI=2.19  p=0.004
```

To evaluate your own algorithm:

```python
from eli_simulation import reference_sample, eli, eli_pvalue, sphere

ref = reference_sample(sphere, -100, 100, dim=10)
e, k = eli(best=1.5, t=1000, ref=ref)
print(e, eli_pvalue(e))
```

## Citation

If you use this code or the ELI metric, please cite:

H. H. Nuha, G. R. Permana, and A. Q. Istiqfarri, "ELI: Evaluation Leverage Index," manuscript submitted to *An International Journal of Optimization and Control: Theories & Applications (IJOCTA)*, 2026.

```bibtex
@unpublished{nuha2026eli,
  title  = {{ELI}: Evaluation Leverage Index},
  author = {Nuha, Hilal Hudan and Permana, Ghifari Ramadhika and Istiqfarri, Ayu Qatrunnada},
  note   = {Manuscript submitted to An International Journal of Optimization and Control: Theories \& Applications (IJOCTA)},
  year   = {2026},
  url    = {https://github.com/hilalnuha/ELI}
}
```
