# Image Captioning Project (modularized from assignment.ipynb)

## Structure
- `captioning/`
  - `config.py` – paths and hyperparameters
  - `preprocess.py` – caption cleaning + tokenizer + train/val split
  - `features.py` – DenseNet201 feature extractor + feature extraction utilities
  - `data.py` – Keras `Sequence` generator for training
  - `model.py` – captioning model architecture
  - `train.py` – training entrypoint (saves model + tokenizer + config)
  - `inference.py` – load artifacts and generate captions
- `api.py` – FastAPI app to serve caption generation

## Quickstart
1) Install deps
```bash
pip install tensorflow fastapi uvicorn pillow pandas numpy tqdm
```

2) Train (adjust paths in `captioning/config.py` or pass CLI args)
```bash
python -m captioning.train --captions_csv Project/data/raw/captions.txt --images_dir Project/data/raw/Images --epochs 50
```

Artifacts are saved to `artifacts/`:
- `model.keras`
- `tokenizer.pkl`
- `config.json`

3) Run API
```bash
uvicorn api:app --reload
```

POST an image to `/caption`.
