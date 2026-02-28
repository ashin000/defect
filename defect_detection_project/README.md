# Defect Detection Project (YOLOv8 + FastAPI + Dashboard)

## Run Instructions

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Ensure MySQL is running and create DB:
   ```sql
   CREATE DATABASE defect_detection;
   ```
3. Configure DB credentials (optional):
   ```bash
   export MYSQL_HOST=localhost
   export MYSQL_PORT=3306
   export MYSQL_USER=root
   export MYSQL_PASSWORD=root
   export MYSQL_DB=defect_detection
   ```
4. Start backend:
   ```bash
   cd backend
   uvicorn main:app --reload
   ```
5. Open frontend:
   - Option A: Open `frontend/index.html` directly in browser.
   - Option B: Serve frontend with any static server.

## Training

```bash
cd model
python train.py --data /path/to/dataset.yaml --epochs 50 --imgsz 640
```

After training, best weights are copied to `model/best.pt`.

## Inference Script

```bash
cd model
python inference.py --image /path/to/test.jpg --weights best.pt --conf 0.25 --output output.jpg
```

## Supported defect classes
- crack
- scratch
- misalignment
- missing_part
