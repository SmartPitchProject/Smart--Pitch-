# Smart Pitch — AI Football Analytics

A Streamlit web application starter for the Smart Pitch project.

## Features in this first web version
- Upload a football video from a phone or computer.
- YOLOv8 person detection.
- Deep SORT temporary player tracking IDs.
- Exploratory K-Means team-colour grouping.
- Annotated MP4 output.
- Player tracking log and player summary CSV files.
- Image-space position-density heatmap.
- ZIP download of generated results.

## Run locally
Python 3.10 or 3.11 is recommended.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a public GitHub repository named `Smart-Pitch`.
2. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
3. Open Streamlit Community Cloud and connect your GitHub account.
4. Create an app, select this repository, branch `main`, and main file `app.py`.
5. Deploy. The public app URL can be opened on mobile and desktop.

## Important technical notes
- The first model run downloads the selected pretrained Ultralytics weights.
- `yolov8n.pt` is the recommended initial model for cloud deployment; `yolov8m.pt` is heavier.
- The current web starter does not yet reproduce every calculation from the original Colab notebook.
- Track IDs are anonymous temporary identities, not confirmed shirt numbers or real player identities.
- Team assignment is an appearance-based estimate.
- The current movement measure is in image pixels. Do not interpret it as metres, speed, or sprint distance.
- Accurate pitch coordinates and physical metrics require reliable pitch calibration and validation.
- This application is an initial deployable web MVP; authentication, persistent match history, OCR, PDF reporting, and full calibrated tactical analytics are future integration tasks.
