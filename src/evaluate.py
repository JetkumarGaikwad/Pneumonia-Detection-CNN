import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix, roc_curve
from tqdm import tqdm
from data_loader import create_data_loaders
from model import get_model

def evaluate_model(model, dataloader, device):
    model.eval()
    
    all_labels = []
    all_probs = []
    all_preds = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.numpy()
            
            outputs = model(images)
            probs = torch.sigmoid(outputs).cpu().numpy().squeeze()
            
            # Handle batch size of 1
            if probs.ndim == 0:
                probs = np.expand_dims(probs, axis=0)
                
            preds = (probs >= 0.5).astype(float)
            
            all_labels.extend(labels)
            all_probs.extend(probs)
            all_preds.extend(preds)
            
    return np.array(all_labels), np.array(all_probs), np.array(all_preds)

def plot_roc_curve(labels, probs, save_path):
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'AUC-ROC = {auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.savefig(save_path)
    plt.close()

def plot_confusion_matrix(labels, preds, save_path):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Non-Pneumonia', 'Pneumonia'],
                yticklabels=['Non-Pneumonia', 'Pneumonia'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig(save_path)
    plt.close()

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Check if test split exists, if not create dataloaders to generate it
    test_csv = os.path.join(args.data_dir, "test_split.csv")
    csv_file = os.path.join(args.data_dir, "Data_Entry_2017.csv")
    
    if not os.path.exists(test_csv):
        print("Test split not found. Creating splits...")
        _, _, test_loader, _ = create_data_loaders(args.data_dir, csv_file, batch_size=args.batch_size)
    else:
        from data_loader import ChestXrayDataset, get_transforms
        from torch.utils.data import DataLoader
        test_dataset = ChestXrayDataset(args.data_dir, test_csv, transform=get_transforms(is_train=False))
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Load model
    model = get_model(model_name=args.model, pretrained=False)
    
    if os.path.exists(args.model_path):
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Loaded weights from {args.model_path}")
    else:
        print(f"Warning: Model weights not found at {args.model_path}. Evaluating untrained model.")
        
    model = model.to(device)
    
    # Evaluate
    labels, probs, preds = evaluate_model(model, test_loader, device)
    
    # Calculate metrics
    acc = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    auc = roc_auc_score(labels, probs)
    
    # Specificity calculation from CM
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    
    print("\n--- Evaluation Results ---")
    print(f"Accuracy:    {acc:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"AUC-ROC:     {auc:.4f}")
    
    # Create plots directory if it doesn't exist
    os.makedirs("results", exist_ok=True)
    
    plot_roc_curve(labels, probs, "results/roc_curve.png")
    plot_confusion_matrix(labels, preds, "results/confusion_matrix.png")
    
    print("\nPlots saved in 'results/' directory.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Pneumonia Detection Model")
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Directory containing dataset and CSV")
    parser.add_argument("--model", type=str, default="resnet50", choices=["resnet50", "densenet121", "densenet169"])
    parser.add_argument("--model_path", type=str, default="models/best_model.pth")
    parser.add_argument("--batch_size", type=int, default=32)
    
    args = parser.parse_args()
    main(args)
