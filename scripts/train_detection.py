import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import gc
import sys
from pathlib import Path
from tqdm import tqdm
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import numpy as np
import argparse

# Add root to path
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

# Model implementations
from ml_modules.detection.models import efficientnet_b4, xception, convnext_tiny

# Configuration
DATA_DIR = root_dir / "datasets" / "deepfake"
MODEL_SAVE_DIR = root_dir / "models" / "detection"
MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters
BATCH_SIZE = 16  # Increased for GPU (VRAM 1.5GB -> ~3GB)
EPOCHS = 25
LR = 3e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()
# Optimized workers for your CPU (Chef/Oven setup)
NUM_WORKERS = 4 if torch.cuda.is_available() else 2

# Transforms
train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

eval_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_loaders():
    train_dataset = datasets.ImageFolder(DATA_DIR / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(DATA_DIR / "val", transform=eval_transform)
    test_dataset = datasets.ImageFolder(DATA_DIR / "test", transform=eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())

    return train_loader, val_loader, test_loader

def train_model(model_name, model_module, force_start_epoch=None):
    print(f"\n{'='*30}")
    print(f"Training Model: {model_name}")
    print(f"{'='*30}")

    train_loader, val_loader, test_loader = get_loaders()
    
    best_val_acc = 0.0
    start_epoch = 0
    checkpoint_path = MODEL_SAVE_DIR / f"{model_name}.pth"
    resume_path = MODEL_SAVE_DIR / f"{model_name}_ckpt.pth"

    model = model_module.get_model(num_classes=1).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=3)
    # Modern AMP API (Step 12)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

    # Resume Logic
    if resume_path.exists():
        print(f"Resuming {model_name} from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        print(f"Resuming from Epoch {start_epoch+1}")
    elif force_start_epoch is not None:
        start_epoch = force_start_epoch - 1
        print(f"Forcing start from Epoch {start_epoch+1}")
        if checkpoint_path.exists():
            print(f"Loading weights from {checkpoint_path}")
            model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        running_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        for images, labels in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE).float().view(-1, 1)
            
            optimizer.zero_grad()
            
            # Modern AMP API
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item() * images.size(0)
            pbar.set_postfix({'loss': loss.item()})

        # Validation
        val_acc, _ = evaluate(model, val_loader, "Val")
        print(f"Epoch {epoch+1} Validation Accuracy: {val_acc:.4f}")

        scheduler.step(val_acc)

        # Save checkpoint for resuming
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_acc': max(val_acc, best_val_acc),
        }, resume_path)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved best model weights to: {checkpoint_path}")

    # Load best and test
    print("\nTesting best model...")
    if checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path))
    test_metrics = evaluate(model, test_loader, "Test", return_all=True)
    
    # Cleanup memory (Step 10)
    del model, optimizer, scheduler, scaler, train_loader, val_loader, test_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return test_metrics

def evaluate(model, loader, desc, return_all=False):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc=f"Evaluating [{desc}]"):
            images, labels = images.to(DEVICE), labels.to(DEVICE).float().view(-1, 1)
            
            # Modern AMP API
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                outputs = model(images)
                probs = torch.sigmoid(outputs)
            
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    
    if return_all:
        precision = precision_score(all_labels, all_preds)
        recall = recall_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds)
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except:
            auc = 0.0
            
        print(f"\nFinal Test Results for model:")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"ROC-AUC:   {auc:.4f}")
        return {"acc": acc, "precision": precision, "recall": recall, "f1": f1, "auc": auc}
    
    return acc, all_probs

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Deepfake Detection Models")
    parser.add_argument("--model", type=str, choices=['efficientnet_b4', 'xception', 'convnext_tiny', 'all'], default='all', help="Model to train")
    parser.add_argument("--resume-epoch", type=int, default=None, help="Epoch to resume from (1-indexed)")
    args = parser.parse_args()

    models_to_train = []
    if args.model == 'all':
        models_to_train = [
            ('efficientnet_b4', efficientnet_b4),
            ('xception', xception),
            ('convnext_tiny', convnext_tiny)
        ]
    else:
        if args.model == 'efficientnet_b4':
            models_to_train = [('efficientnet_b4', efficientnet_b4)]
        elif args.model == 'xception':
            models_to_train = [('xception', xception)]
        elif args.model == 'convnext_tiny':
            models_to_train = [('convnext_tiny', convnext_tiny)]

    results = {}
    for name, module in models_to_train:
        results[name] = train_model(name, module, force_start_epoch=args.resume_epoch)
    
    print("\n\n" + "="*50)
    print("TRAINING COMPLETED")
    print("="*50)
    for m, m_res in results.items():
        print(f"{m}: Acc={m_res['acc']:.4f}, F1={m_res['f1']:.4f}")
