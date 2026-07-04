# 🌀 Hurricane Damage Classification

Binary classification of satellite images — **damage** vs **no damage** — from areas affected by Hurricane Harvey (Texas, 2017), using transfer learning with **MobileNetV2**.

## Results

| Metric | Value |
|---|---|
| Test Accuracy | **91.45%** |
| Test Loss | 0.1995 |

| Accuracy | Loss | Confusion Matrix |
|---|---|---|
| ![Accuracy](accuracy.png) | ![Loss](loss.png) | ![Confusion Matrix](confusion_matrix.png) |

## Dataset

[Satellite Images of Hurricane Damage](https://www.kaggle.com/datasets/kmader/satellite-images-of-hurricane-damage) (Kaggle, CC BY 4.0)

- **Train:** 10,000 images (5,000 damage / 5,000 no damage)
- **Validation:** 2,000 images
- **Test:** 2,000 images

## Model

- **Base:** MobileNetV2 pretrained on ImageNet (frozen)
- **Head:** GlobalAveragePooling → Dropout(0.3) → Dense(128, ReLU) → Dropout(0.3) → Dense(1, sigmoid)
- **Training:** Adam (lr=1e-4), binary crossentropy, data augmentation (rotation, zoom, horizontal flip), early stopping on validation loss

See [`Hurricane_Damage_Classification.ipynb`](Hurricane_Damage_Classification.ipynb) for the full training pipeline (runs on Google Colab with GPU).

## Web App (Streamlit)

Upload satellite images and get instant damage predictions with confidence scores.

### Run locally

```bash
# Requires Python 3.11–3.13 (TensorFlow does not yet support 3.14)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Project Structure

```
├── app.py                                  # Streamlit web app
├── Hurricane_Damage_Classification.ipynb   # Training notebook (Colab)
├── Hurricane_Damage_MobileNetV2.keras      # Trained model
├── requirements.txt
├── accuracy.png / loss.png / confusion_matrix.png
```
