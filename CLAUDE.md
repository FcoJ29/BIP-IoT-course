# Instructions for Claude

## Training environment

- Run all training, evaluation and export code in the conda environment `probarGPU`:
  `conda run -n probarGPU python ...`
- **Never modify `probarGPU`.** No `pip install`, `conda install`, updates or removals. If a package is missing, work without it.
- Available there: Python 3.10, PyTorch 2.6 (CUDA works), NumPy 1.26, pandas 2.2, scikit-learn 1.4, matplotlib 3.10. seaborn, scapy and pyshark are **not** installed — plot with matplotlib only.
- Train on the GPU when available, falling back to CPU so the scripts also run on teammates' machines.

## Documentation

- `PLAN.md` and `README.md` are read by teammates who are engineering students with little ML background and no access to this machine. Explain ML concepts in plain words.
- Do not mention the `probarGPU` environment, conda, or this machine's hardware in `PLAN.md` or `README.md`. Give only package names and versions where needed.

## Real-time inference

- It uses a separate, new, minimal Python environment (never `probarGPU`), light enough for a low-power laptop.
