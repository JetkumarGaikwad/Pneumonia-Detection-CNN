import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from data_loader import create_data_loaders
from model import get_model
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        return torch.mean(F_loss)

def train_one_epoch(model, dataloader, criterion, optimizer, device, scaler=None, accum_steps=1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    optimizer.zero_grad()
    
    pbar = tqdm(dataloader, desc="Training")
    for i, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)
        
        # Use AMP if scaler is provided
        if scaler is not None:
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
                
            # Scale loss by accum_steps to average gradients
            scaler.scale(loss / accum_steps).backward()
            
            if (i + 1) % accum_steps == 0 or (i + 1) == len(dataloader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            (loss / accum_steps).backward()
            
            if (i + 1) % accum_steps == 0 or (i + 1) == len(dataloader):
                optimizer.step()
                optimizer.zero_grad()
        
        running_loss += loss.item() * images.size(0)
        
        predicted = (torch.sigmoid(outputs) >= 0.5).float()
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': loss.item(), 'acc': correct/total})
        
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validation"):
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            
            predicted = (torch.sigmoid(outputs) >= 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Prepare data
    csv_file = os.path.join(args.data_dir, "Data_Entry_2017.csv")
    if not os.path.exists(csv_file):
        print(f"Error: CSV file not found at {csv_file}")
        print("Please ensure the dataset is properly extracted.")
        return
        
    train_loader, val_loader, test_loader, pos_weight = create_data_loaders(
        args.data_dir, csv_file, batch_size=args.batch_size
    )
    
    # 2. Setup model
    model = get_model(model_name=args.model, freeze_backbone=args.freeze_backbone).to(device)
    
    # 3. Setup loss and optimizer
    # Use Focal Loss to handle the extreme class imbalance smoothly
    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Initialize AMP Scaler
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    
    # 4. Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    for epoch in range(args.epochs):
        print(f"\\nEpoch {epoch+1}/{args.epochs}")
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler, args.accum_steps)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        scheduler.step()
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        
        # Early stopping and model saving
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(args.save_dir, "best_model.pth"))
            print("Saved best model.")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break
                
    print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Pneumonia Detection Model")
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Directory containing dataset and CSV")
    parser.add_argument("--model", type=str, default="resnet50", choices=["resnet50", "densenet121", "densenet169"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16, help="Physical batch size (reduce if OOM)")
    parser.add_argument("--accum_steps", type=int, default=2, help="Gradient accumulation steps for effective batch size")
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze pretrained model backbone for faster training")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--save_dir", type=str, default="models", help="Directory to save model")
    
    args = parser.parse_args()
    main(args)
