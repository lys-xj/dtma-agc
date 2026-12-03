# Data preprocessing

The main training scripts read dense text files from `data/` and edge lists from `graph/`.

Required files are:

| Dataset | Features | Labels | Graph |
|---|---|---|---|
| ACM | `data/acm.txt` | `data/acm_label.txt` | `graph/acm_graph.txt` |
| DBLP | `data/dblp.txt` | `data/dblp_label.txt` | `graph/dblp_graph.txt` |
| HHAR | `data/hhar.txt` | `data/hhar_label.txt` | `graph/hhar15_graph.txt` |
| Reuters | `data/reuters.txt` | `data/reuters_label.txt` | `graph/reuters20_graph.txt` |
| USPS | `data/usps.txt` | `data/usps_label.txt` | `graph/usps10_graph.txt` |

## ACM

The repository already contains the ACM sample features, labels, and native graph. The loader applies TF-IDF and L2 normalization to the original feature matrix. The optional conversion script writes `data/acm_tfidf_l2.txt` without overwriting `data/acm.txt`.

```bash
python preprocess/prepare_acm.py
```

## DBLP

Place the 334-dimensional bag-of-words features, labels, and native edge list in a local directory, then run:

```bash
python preprocess/prepare_dblp.py --features path/to/dblp.txt --labels path/to/dblp_label.txt --edges path/to/dblp_edges.txt
```

## HHAR

The paper uses the standard 561-dimensional statistical feature representation. The raw UCI sensor CSV files do not automatically contain these 561 features, so the script expects the precomputed benchmark feature matrix.

```bash
python preprocess/prepare_hhar.py --features path/to/hhar_features.txt --labels path/to/hhar_labels.txt
```

## Reuters

The script samples 10,000 documents with seed 42, builds a 2,000-dimensional TF-IDF representation, and applies L2 normalization. The input must contain integer labels `0,1,2,3` for the four selected classes.

```bash
python preprocess/prepare_reuters.py --input path/to/reuters.jsonl --text-field text --label-field label
```

Add `--stratified` if class-balanced sampling is desired. The paper states fixed-seed random sampling, so the default is non-stratified sampling.

## USPS

The OpenML USPS dataset contains 9,298 256-dimensional samples. The script scales pixel values to `[0,1]` and applies L2 normalization by default.

```bash
python preprocess/prepare_usps.py --source openml
```

## Build k-NN graphs

HHAR, Reuters, and USPS use mutual k-NN graphs. The graph parameters are read from `configs/datasets.json`.

```bash
python calcu_graph.py --dataset hhar
python calcu_graph.py --dataset reuters
python calcu_graph.py --dataset usps
```

The generated edge files contain `source target weight` rows with binary weights. ACM and DBLP use their native graphs and are not rebuilt unless `--force` is supplied.
