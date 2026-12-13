# Model-Based Parameter Tuning for Locality Sensitive Hashing

Big Data Analytics semester project. A sample-based performance model chooses the LSH parameters
**K** (hashes per table), **L** (tables) and **w** (E2LSH bucket width) for a target recall, without
building and testing many full indexes. Compared with grid search, Optuna and textbook theory on
SIFT1M, GloVe-100 and GIST1M (ann-benchmarks), with Spark and Hadoop versions of the expensive sampling step.

Background: Dong et al., CIKM 2008 (performance model); Slaney et al., 2012 (optimal LSH parameters).
This project re-evaluates that model-based idea on modern embedding benchmarks and benchmarks it against black-box tuners.

## Architecture
```
 raw HDF5 / fvecs
       |  preprocessing/prepare_dataset.py   (validate, normalize, shard -> .npy, optional Hadoop text)
       v
 sharded base vectors + queries ---------------------------------------------+
       |                                                                      |
       | spark/spark_distance_sample.py  (or hadoop/knn_mapper+reducer)       |
       v   exact k-NN distances + background distances of sample queries      |
 sample.npz                                                                   |
       |  spark/tune_from_sample.py  -> lsh_tuner.model.tune (recall + cost model, optimizer)
       v                                                                      |
 params.json (K, L, w, predicted recall/selectivity)                          |
       |  spark/spark_lsh_eval.py  (sharded LSH, same hash functions per shard)
       v                                                                      v
 measured recall / selectivity  <----  run_experiment.py (single machine: baselines, prediction study, sample-size study)
```

## Repository layout
| Path | Purpose |
|---|---|
| `lsh_tuner/` | Core library: `collision.py` (p(d), 1-(1-p^K)^L), `lsh.py` (E2LSH/SimHash index), `model.py` (distance sample, recall/cost model, `tune`, gamma fit), `baselines.py` (grid, Optuna, theory), `evaluate.py`, `data.py`, `plots.py` |
| `run_experiment.py` | Single-machine experiments: `compare`, `prediction`, `sample_size` |
| `preprocessing/` | `download_data.py` (fetch datasets), `prepare_dataset.py` (validation, normalization, sharding, Hadoop text export) |
| `spark/` | PySpark jobs: distributed exact kNN + sampling, tuning from a sample, sharded LSH evaluation |
| `hadoop/` | Hadoop Streaming mapper/reducer for the exact kNN sampling job, and a launch script |
| `tests/` | 11 tests (formulas, tuner accuracy, preprocessing, Hadoop scripts, Spark jobs) |
| `results/` | CSV files and plots from the experiments reported in the project report |

## Setup
```
pip install -r requirements.txt          # Spark jobs additionally need Java 17 or 21
python -m pytest -q                      # 11 tests; Spark tests are skipped if pyspark is missing
```

## 1. Get and preprocess data
```
python preprocessing/download_data.py sift-128-euclidean glove-100-angular
python preprocessing/prepare_dataset.py --hdf5 data/sift-128-euclidean.hdf5 --metric l2 --max-base 200000 --hadoop-text
python preprocessing/prepare_dataset.py --hdf5 data/glove-100-angular.hdf5 --metric angular --max-base 200000
python preprocessing/prepare_dataset.py --synthetic --metric l2 --max-base 20000      # tiny test set, no download
```
Output goes to `data/prepared/<name>/` (shards `base_*.npy`, `queries.npy`, `meta.json`).
Angular data is L2-normalized; rows with NaN/inf are dropped.
For a cluster, copy the prepared folder to HDFS: `hdfs dfs -put data/prepared/<name> /user/$USER/<name>`.

## 2. Single-machine experiments (produced the reported results)
```
python run_experiment.py --hdf5 data/sift-128-euclidean.hdf5 --metric l2 --max-base 200000                      # compare
python run_experiment.py --hdf5 data/sift-128-euclidean.hdf5 --metric l2 --max-base 200000 --mode prediction
python run_experiment.py --hdf5 data/sift-128-euclidean.hdf5 --metric l2 --max-base 200000 --mode sample_size
python run_experiment.py --hdf5 data/glove-100-angular.hdf5 --metric angular --max-base 200000 --mode prediction
```
Results are written to `results/`. `compare` also prints the gamma-fit statistic; copy it into your notes.
The Optuna baseline needs `optuna` installed (the uploaded result files do not contain an Optuna row).

## 3. Spark pipeline
```
python spark/spark_distance_sample.py --data-dir data/prepared/sift-128-euclidean --k 10 \
       --n-sample-queries 200 --out results/sift_sample.npz --master "local[4]"
python spark/tune_from_sample.py --sample results/sift_sample.npz --target-recall 0.9 --out results/sift_params.json
python spark/spark_lsh_eval.py --data-dir data/prepared/sift-128-euclidean --params results/sift_params.json \
       --query-offset 200 --n-queries 300 --out results/sift_spark_eval.json --master "local[4]"
```
On a cluster use `spark-submit --master yarn ...` with an `hdfs://` `--data-dir`.
Each shard builds an LSH index with the same seed (identical hash functions); merged per-shard top-k lists equal the
single-machine result (checked in `tests/test_distributed.py`).

## 4. Hadoop Streaming (exact kNN sampling job)
```
export HADOOP_STREAMING_JAR=/path/to/hadoop-streaming.jar
./hadoop/run_streaming.sh data/prepared/sift-128-euclidean/queries.npy /user/$USER/sift/input /user/$USER/sift/output l2 10 200
```
The mapper keeps a running top-k per query (in-mapper combining); the reducer merges the lists. Needs Python 3 and numpy on every node.

## Reported results (k = 10, target recall 0.9)
Base vectors: 200,000 for SIFT1M and GloVe-100, 100,000 for GIST1M. Cost is in distance-computation units (see `lsh_tuner/model.py`).

| Dataset | Method | K | L | Recall | Selectivity | Cost | Memory (MB) | Tuning time |
|---|---|---|---|---|---|---|---|---|
| GloVe-100 | Model | 14 | 468 | 0.891 | 0.114 | 30,252 | 1125.8 | 0.09 s |
| GloVe-100 | Grid search | 8 | 80 | 0.970 | 0.455 | 91,751 | 192.3 | 125.7 s |
| GloVe-100 | Optuna | 9 | 98 | 0.960 | 0.352 | 71,391 | 235.6 | 105.4 s |
| GloVe-100 | Theory | 13 | 110 | 0.591 | 0.048 | 11,212 | 264.6 | formula |
| SIFT1M (Euclidean) | Model | 18 | 167 | 0.873 | 0.042 | 11,709 | 402.3 | 1.2 s |
| SIFT1M (Euclidean) | Grid search | 16 | 160 | 0.955 | 0.075 | 17,799 | 385.3 | 2,877.9 s |
| SIFT1M (Euclidean) | Theory | 25 | 242 | 0.522 | 0.005 | 7,627 | 583.9 | formula |
| SIFT1M (angular) | Model | 24 | 127 | 0.868 | 0.042 | 11,702 | 306.4 | 0.2 s |
| SIFT1M (angular) | Grid search | 24 | 160 | 0.898 | 0.048 | 13,847 | 386.0 | 208.2 s |
| SIFT1M (angular) | Optuna | 16 | 36 | 0.906 | 0.103 | 21,253 | 86.7 | 98.1 s |
| SIFT1M (angular) | Theory | 36 | 266 | 0.519 | 0.005 | 11,175 | 643.3 | formula |
| GIST1M | Model | 17 | 168 | 0.843 | 0.276 | 30,764 | 212.6 | 0.8 s |
| GIST1M | Grid search | 16 | 160 | 0.886 | 0.340 | 36,924 | 201.8 | 3,328.4 s |
| GIST1M | Optuna | 15 | 22 | 0.856 | 0.409 | 41,300 | 27.7 | 1,220.7 s |
| GIST1M | Theory | 24 | 177 | 0.506 | 0.060 | 10,589 | 228.7 | formula |

Predicted-vs-measured recall (15 random configurations each): mean absolute error 0.009 on GloVe-100, 0.022 on GIST1M,
0.036 on SIFT1M (Euclidean). The model is optimistic on the two image datasets and unbiased on GloVe.
See `results/*.png` and the project report.

Result files (`results/`):
- `*_compare.csv`, `*_prediction.csv`, `*_sample_size.csv`, `*_prediction.png`: first set of runs.
- `glove-100-angular_compare_1.csv`: rerun of the GloVe comparison with Optuna (same recall, selectivity and parameters; timings differ). The table above uses it.
- `sift-128-euclidean_compare_1.csv`: SIFT1M comparison with a **SimHash (angular) run**: no bucket width column and 6 grid builds, unlike the Euclidean run. It is reported as "SIFT1M (angular)" above.
- `*_prediction_1.csv`: identical to the first prediction files.
- `gist-960-euclidean_*`: GIST1M (100,000 vectors; Optuna with 30 trials).

## Limitations and honest notes
- Experiments ran on a single machine. The Spark jobs were tested in local mode and the Hadoop scripts through a simulated
  map-sort-reduce pipeline; neither has been run on a real cluster, so no cluster speedups are claimed.
- Sample queries' exact neighbors are computed against the full dataset (O(m n d)), which is why that step is distributed.
- Grid search reuses one index per (w, K) for all L values, so it is a stronger baseline than a naive grid.
- The model assumes independent hash functions and that test queries resemble sample queries.
- The cost model contains no memory term unless `mem_budget_bytes` is set; the model's GloVe choice (L = 468) uses 5.9x the memory of grid search's and 4.8x that of Optuna's.
- All four model configurations landed below the 0.9 target on held-out queries (0.843 to 0.891); grid search and Optuna also missed it in 3 of 7 runs, so the sample-to-test gap affects every tuner.
- Wall-clock times vary up to about 2x between runs (the two GloVe runs differ); compare selectivity and cost, and tuning times only by order of magnitude.
- Single-probe LSH only; multi-probe and per-query adaptive probing are future work.

## Publish to GitHub
```
git init && git add . && git commit -m "LSH parameter tuning project"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```
(`data/` is git-ignored; datasets are downloaded by `preprocessing/download_data.py`.)
