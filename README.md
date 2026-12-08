# Real-Time AI-Based Crowd Behavior Analysis and Early Hazard Prediction System

**Department of Information Technology, UIET, CSJM University, Kanpur**

## Setup & Execution

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Train and save the Isolation Forest anomaly detection model:
   ```bash
   python train_anomaly_model.py
   ```

3. Set your video source in `config.py` (`VIDEO_SOURCE = 0` for webcam/CCTV or `"sample_videos/crowd.mp4"` for recorded video).

4. Run the application:
   ```bash
   python app.py
   ```

5. Open `http://127.0.0.1:5000` in your browser.
