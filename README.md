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

## Files

- `eli_simulation.py`: the metric, six benchmark functions, RS/GA/PSO/DE/GWO, and all experiments, tables and figures (about 3 minutes; `--quick` for a 10-second test)

## Usage

```
pip install numpy scipy matplotlib
python eli_simulation.py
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
