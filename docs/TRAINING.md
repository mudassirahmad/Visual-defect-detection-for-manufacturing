# Training guide (full MVTec AD — 15 products)

All products are trained and enabled locally. Use this when retraining on Colab.

## Products

bottle, cable, metal_nut, pill, capsule, carpet, grid, hazelnut, leather, screw, tile, toothbrush, transistor, wood, zipper

## Local artifacts

| Item | Location |
|---|---|
| YOLO labels | `data/yolo/<product>/` |
| Weights | `models/router`, `models/yolo`, `models/patchcore` |
| Config | `configs/products.yaml` |
| Notebook | `notebooks/train_all.ipynb` |
| Shift eval | `reports/shift_eval_summary.md` |

## Pack for Colab

```powershell
python scripts/pack_colab_upload.py
# → dist/colab_all_upload.zip  (labels + code; dataset separate on Drive)
```

Upload zip + your `dataset/` folder to Google Drive.

## Colab order

1. Runtime → GPU  
2. Unzip pack to `/content/vdd`, put `dataset/` under `/content/vdd/dataset/`  
3. Open `notebooks/train_all.ipynb`  
4. Install deps → restart session if needed  
5. Router → YOLO (`--wave all`) → PatchCore (all 15)  
6. Download `wave_all_models.zip` → extract into local `models/`  
7. `python scripts/enable_trained_products.py`  
8. Restart API / Streamlit  

## Domain-shift eval (local)

```powershell
python scripts/evaluate_shifts.py --wave all --limit 30
```

## Optional subset runs

```powershell
python scripts/train_yolo.py --wave A          # first 4 only
python scripts/train_yolo.py --wave Rest       # other 11 only
python scripts/train_yolo.py --products screw cable
```
