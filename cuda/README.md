# CUDA version — UNTESTED / 待测

This CUDA port was written **without access to a GPU or nvcc**. It has
never been compiled or run. Treat it as a starting point, not a result.

Build (guess):

```bash
nvcc -O3 -std=c++17 -o seed-search-cuda cuda/seed_search.cu
```

Validate before trusting it, against the CPU version:

```bash
python3 tests/make_synthetic.py 1234567 200 /tmp/long.json
./build/seed-search /tmp/long.json 1200000 1300000 2 200        # CPU: FULL-MATCH seed=1234567
./seed-search-cuda /tmp/long.json 1200000 1300000               # must agree
python3 tests/make_synthetic.py 1234567 200 /tmp/approx.json --perturb
./seed-search-cuda /tmp/approx.json 1200000 1300000 --score     # top: seed=1234567 score=120
```

Known weaknesses: score mode keeps a 624-word mt19937 state per thread
in local memory (poor occupancy); exact mode is the promising path.
Reports of compile fixes, correctness, and speed on real hardware are
very welcome — that is what would promote this out of `cuda/`.
