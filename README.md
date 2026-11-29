# puredrop-cod-inspection

<!-- EVALUATION RESULTS -->
# Model Evaluation Results

**Validation image pairs:** 200

| Metric | Validation Result |
|---|---:|
| S-measure | 0.056253 |
| E-measure (adaptive) | 0.130867 |
| Weighted F-measure | 0.140781 |
| MAE | 0.943747 |

## Prediction Visualizations

![prediction_1.png](docs\prediction_1.png)

![prediction_2.png](docs\prediction_2.png)

![prediction_3.png](docs\prediction_3.png)

## Project Overview

PureDrop Dairy Camouflaged Object Detection is a Deep Learning project designed to identify camouflaged objects in images for quality inspection.

## Technologies Used

- Python
- PyTorch
- OpenCV
- Gradio
- NumPy
- Pillow

## Project Files

- `app.py` – Gradio web application
- `model.py` – Deep learning model
- `dataset.py` – Dataset preparation
- `download_dataset.py` – Dataset download
- `evaluate.py` – Model evaluation
- `model_best.pth` – Trained model checkpoint
- `requirements.txt` – Required Python packages

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
python app.py
```

## Usage

1. Upload an image.
2. Submit the image.
3. View the predicted segmentation mask.

## Project Status

Model evaluation and local Gradio application testing have been completed.

**Public deployment:** Not available yet.
