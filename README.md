# AI-Based Crowd Behavior Analysis & Early Hazard Prediction

Major project: UIET, CSJM University, Kanpur.

## Architecture

- YOLOv8: detects people in each video frame.
- DeepSORT: tracks detected people across frames.
- Density heatmap: calculates crowd distribution over a grid.
- Isolation Forest + motion/density rules: flags unusual crowd behavior.
- Flask: dashboard, video upload, processed streams and telemetry.
- SQLite: stores generated alert records.

## Run locally (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and upload an MP4/AVI/MOV/MKV crowd video.
The first run downloads the official `yolov8n.pt` weights automatically.

## Deploy on Render using GitHub

1. Extract this project ZIP.
2. Create a new GitHub repository (for example `crowd-hazard-prediction`).
3. Upload the *contents* of this folder to the repository root. `app.py`, `requirements.txt`, `config.py`, `modules/`, `templates/`, `static/`, and `models/` must be at the root level, not inside an extra nested folder.
4. On Render, choose **New + > Web Service** and connect the GitHub repository.
5. Use these settings:
   - Runtime: Python
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn --workers 1 --threads 8 --timeout 120 app:app`
   - Health check path: `/health`
6. Choose an instance with sufficient RAM for PyTorch/YOLO inference. A 2 GB RAM instance is a more realistic starting point; the free 512 MB instance may run out of memory.
7. Deploy. The first YOLO model initialization downloads `yolov8n.pt`, so the first uploaded-video analysis may take longer.
8. Open the Render URL, select a crowd video, and click **Upload & Start Analysis**.

## Important deployment notes

- A cloud service cannot directly open your laptop webcam. Upload a recorded video in the dashboard. A remotely reachable CCTV stream would require additional stream configuration and network access.
- Render's local filesystem is ephemeral on free instances. Uploaded videos and the SQLite database may be lost when the service restarts/redeploys. For a persistent production deployment, use a persistent disk or external database/object storage.
- Keep one Gunicorn worker. The video-processing pipeline and latest frames are held in process memory. Multiple workers would each create separate in-memory state.
- This is a project demonstration/prototype, not a certified public-safety system. Validate predictions with representative labelled videos before making real safety decisions.

## Train the Isolation Forest again (optional)

```powershell
python train_anomaly_model.py
```

This overwrites `models/isolation_forest.pkl`.
