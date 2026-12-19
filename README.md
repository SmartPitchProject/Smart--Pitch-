# Smart Pitch — AI Football Analytics

Streamlit interface for the original Smart Pitch Google Colab analytics notebook.

## Analysis pipeline

The Streamlit app delegates match analysis to `colab_engine.py`, ported from
`SmartPitch CODE.ipynb`. It retains the notebook's processing flow and default
settings:

- YOLOv8m tiled detection over the calibrated pitch area (1280 px tiles, 0.25 confidence).
- DeepSORT with the notebook's custom HSV torso appearance embeddings.
- Team assignment from LAB jersey colours using KMeans.
- Optional EasyOCR shirt-number recognition, with the notebook's minimum player height.
- Tracklet stitching and shirt-number identity resolution.
- Perspective mapping into pitch coordinates in metres.
- Player distance, speed, coverage and sprint metrics.
- Individual and team heatmaps, ControlZone, territory timeline, team shape and defensive-line estimates.
- Original annotated-video layout: player labels on the match, the tracked-player badge at top-left, and the tactical mini-pitch centered along the bottom.
- PDF report, CSV exports and SQLite database.

## Run locally

Python 3.10 or 3.11 is recommended.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

Deploy branch `main`, with `app.py` as the main file.

The first run downloads model weights and initializes EasyOCR. CPU-only hosting can
be substantially slower than a GPU-backed Colab runtime. Different hardware,
library versions, detector runtime and video codecs can cause small differences
in detections and track identities; exact numeric equality across different
runtimes is not guaranteed.

## Reference

`SmartPitch CODE.ipynb` is the original Colab notebook. Keep its settings and
processing functions aligned with `colab_engine.py` when making future changes.
