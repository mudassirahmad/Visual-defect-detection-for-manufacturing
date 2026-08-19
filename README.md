# Visual Defect Detection for Manufacturing

Multi-product visual QA for manufactured parts (full **MVTec AD** — 15 products):

- **Product router** — auto-detects which product an image is
- **YOLO11** — localizes and labels *known* defect types
- **PatchCore (anomalib)** — flags *unknown* anomalies from good-only training
- **Confidence layer** — routes uncertain cases to human review
- **Domain-shift eval** — measures degradation under lighting/blur/rotation
- **MLOps** — FastAPI + Streamlit + SQLite logging + Docker

## Design

| Piece | Choice |
|---|---|
| Dataset | MVTec AD (all 15 categories in `dataset/`) |
| Known defects | YOLO11n per product |
| Unknown defects | PatchCore via anomalib 1.2 (train on Colab) |
| Product ID | Auto-router + manual override |
| Serve | CPU locally / Docker; train on Colab GPU |

## How weights are selected

1. Router (or UI override) returns `product_id`
2. `configs/products.yaml` maps that id → YOLO path + PatchCore dir + thresholds
3. Only `enabled: true` products are served

## Quick start (local)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# Terminal 1 — API
uvicorn vdd.api.main:app --reload --port 8000

# Terminal 2 — UI
streamlit run app/streamlit_app.py
```

- API docs: http://localhost:8000/docs  
- UI: http://localhost:8501  

## Project layout

```
configs/products.yaml     # product → weights registry
dataset/                  # MVTec AD
models/                   # router + yolo + patchcore weights
src/vdd/                  # registry, models, inference, api, db
app/streamlit_app.py      # upload UI + monitoring
scripts/                  # train / eval / pack helpers
notebooks/train_all.ipynb # Colab training (all 15)
reports/                  # domain-shift results
```

## Training on Colab

See [`docs/TRAINING.md`](docs/TRAINING.md).

```powershell
python scripts/pack_colab_upload.py
# open notebooks/train_all.ipynb on Colab GPU
```

## Domain-shift results

See [`reports/shift_eval_summary.md`](reports/shift_eval_summary.md).

## API

- `GET /health`
- `GET /products`
- `POST /predict`
- `POST /predict_with_confidence`
- `GET /metrics/summary`
