# Pneumonia Detection from Chest X-rays

This project implements a deep learning system for detecting pneumonia from chest X-ray images using the ChestX-ray14 dataset.

## Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Dataset:
   - Ensure you have downloaded the ChestX-ray14 dataset.
   - Extract the images into `data/raw/images/`.
   - Place the metadata file `Data_Entry_2017.csv` into `data/raw/`.

## Running the Code

### 1. Training the Model
To train the model (default is ResNet-50):
```bash
python src/train.py --data_dir data/raw --epochs 50 --batch_size 32
```
Check `python src/train.py --help` for more arguments (like `--model DenseNet121`).

### 2. Evaluation
To evaluate a trained model on the test set:
```bash
python src/evaluate.py --data_dir data/raw --model_path models/best_model.pth
```

### 3. Inference
To predict on a single image:
```bash
python src/inference.py --image_path path/to/image.png --model_path models/best_model.pth
```

## Project Structure
- `src/`: Python source code for data loading, modeling, training, and evaluation.
- `notebooks/`: Jupyter notebooks for EDA and experimentation.
- `models/`: Saved model checkpoints.
- `data/`: Raw and processed dataset files.
