# VecOps-Bench

VecOps-Bench measures how often a vector index retrieves the correct nearest neighbors as vectors are deleted and replaced.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

## Results from the December 2025 experiment

Each run started with 9.99 million vectors. Each cycle replaced 100,000 vectors and measured recall@10 again. The table links the four runs used in the manuscript. The last column averages the combined delete and insert times over ten cycles.

| Run | Initial recall@10 | Recall@10 after ten cycles | Mean delete + insert time |
| --- | ---: | ---: | ---: |
| [Milvus](results_v2/churn/milvus_churn_20251218_192156.json) | 97.84% | 89.28% | 37 s |
| [Weaviate](results_v2/churn/weaviate_churn_20251219_075611.json) | 81.80% | 79.06% | 204 s |
| [pgvector](results_v2/churn/pgvector_churn_20251219_092205.json) | 83.13% | 75.06% | 1,394 s |
| [Chroma](results_v2/churn/chroma_churn_20251219_163520.json) | 88.99% | 81.61% | 1,458 s |

---

## Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.9+
- 64GB+ RAM recommended for 10M scale

### Run Benchmark

```bash
# Clone repository
git clone https://github.com/debu-sinha/vecops-bench.git
cd vecops-bench

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Start databases
docker-compose up -d

# Run baseline benchmark
python scripts/run_benchmark_v2.py --scale 1000000

```

To inspect a recorded churn run using only Python's standard library:

```bash
python -m json.tool results_v2/churn/milvus_churn_20251218_192156.json
```

---

## Methodology

### Dataset
- **Primary**: Cohere Wikipedia embeddings (9.99M × 768 dimensions)
- **Validation**: SIFT1M (1M × 128 dimensions)

### HNSW Parameters (Standardized)
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| M | 16 | Industry standard |
| ef_construction | 128 | Balanced build/quality |
| ef_search | 100 | Balanced recall/latency |

### Churn Protocol
1. Load 9.99M vectors + 10K held-out queries
2. Each cycle: DELETE 100K oldest + INSERT 100K new
3. Measure Recall@10 after each cycle
4. 10 cycles = 10% total corpus turnover

---

## Databases Tested

| Database | Version | Status |
|----------|---------|--------|
| [Milvus](https://milvus.io/) | 2.3.4 | ✅ Complete |
| [pgvector](https://github.com/pgvector/pgvector) | 0.8.0 | ✅ Complete |
| [Weaviate](https://weaviate.io/) | 1.27.0 | ✅ Complete |
| [Chroma](https://www.trychroma.com/) | 0.6.3 | ✅ Complete |
| [Qdrant](https://qdrant.tech/) | 1.7.4 | ⚠️ Delete timeouts |

---

## Project Structure

```
vecops-bench/
├── src/
│   ├── databases/          # Database adapters
│   ├── metrics/            # Recall computation
│   └── resilience/         # Cold start, crash recovery
├── scripts/
│   ├── run_benchmark_v2.py # Baseline benchmark
│   ├── run_churn_test_v2.py # Temporal drift analysis
│   ├── run_sift1m_*.py     # SIFT1M validation
│   └── generate_vldb_figures.py # Publication figures
├── paper/
│   ├── vecops_bench_vldb2026.tex # Benchmark manuscript
│   ├── figures/            # Publication figures
│   └── CLAIMS_VALIDATION.md # Data verification
├── results_v2/             # Experimental results (JSON)
└── docker-compose.yaml     # Database containers
```

---

## Reproducing Results

### Generate Publication Figures

```bash
python scripts/generate_vldb_figures.py
# Output: paper/figures/fig1_recall_degradation.pdf (etc.)
```

### Validate Paper Claims

[The manuscript notes](paper/CLAIMS_VALIDATION.md) identify the result files used for the recall curves.

---

## Hardware

**AWS EC2 Instance**:
- Type: Memory-optimized (i4i.4xlarge or similar)
- RAM: 128GB
- vCPUs: 16
- Storage: NVMe SSD

---

## Citation

```bibtex
@misc{sinha2025vecops,
  title={{VecOps-Bench}},
  author={Sinha, Debu},
  year={2025},
  url={https://github.com/debu-sinha/vecops-bench}
}
```

---

## License

[MIT License](https://opensource.org/licenses/MIT).

---

## Contact

- **Author**: Debu Sinha
- **GitHub**: [@debu-sinha](https://github.com/debu-sinha)
- **Issues**: [GitHub Issues](https://github.com/debu-sinha/vecops-bench/issues)
