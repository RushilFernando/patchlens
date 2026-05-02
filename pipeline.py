

import os
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from tqdm import tqdm
import matplotlib.pyplot as plt


CONFIG = {
    "data_dir": "./data",
    "model_dir": "./models",
    "results_dir": "./results",
    "img_size": 224,
    "num_classes": 43,
    "batch_size": 64,
    "num_epochs": 15,
    "learning_rate": 1e-4,    
    "val_split": 0.2,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, test_transform


def download_and_prepare():
    os.makedirs(CONFIG["data_dir"], exist_ok=True)
    os.makedirs(CONFIG["model_dir"], exist_ok=True)
    os.makedirs(CONFIG["results_dir"], exist_ok=True)

    train_transform, test_transform = get_transforms()

    print("Downloading GTSRB training set...")
    full_train = datasets.GTSRB(
        root=CONFIG["data_dir"], split="train",
        download=True, transform=train_transform,
    )

    print("Downloading GTSRB test set...")
    test_set = datasets.GTSRB(
        root=CONFIG["data_dir"], split="test",
        download=True, transform=test_transform,
    )

    total = len(full_train)
    val_size = int(total * CONFIG["val_split"])
    train_size = total - val_size
    train_set, val_set = random_split(
        full_train, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"Dataset ready:")
    print(f"  Training:   {len(train_set)} images")
    print(f"  Validation: {len(val_set)} images")
    print(f"  Test:       {len(test_set)} images")
    return train_set, val_set, test_set


def get_dataloaders(train_set, val_set, test_set):
    train_loader = DataLoader(train_set, batch_size=CONFIG["batch_size"],
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=CONFIG["batch_size"],
                            shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=CONFIG["batch_size"],
                             shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, val_loader, test_loader


def build_model():
    """ResNet-18 with full backbone trainable (gets 99% on GTSRB)."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, CONFIG["num_classes"])
    model = model.to(CONFIG["device"])
    print(f"Model built: ResNet-18 -> {CONFIG['num_classes']} classes")
    print(f"Device: {CONFIG['device']}")
    return model


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="Training", leave=False):
        images = images.to(CONFIG["device"])
        labels = labels.to(CONFIG["device"])
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return running_loss / total, correct / total


def validate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images = images.to(CONFIG["device"])
            labels = labels.to(CONFIG["device"])
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return running_loss / total, correct / total


def train(model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    print(f"\nTraining for {CONFIG['num_epochs']} epochs...\n")
    for epoch in range(CONFIG["num_epochs"]):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = validate(model, val_loader, criterion)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch+1}/{CONFIG['num_epochs']}  "
              f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  "
              f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(),
                       os.path.join(CONFIG["model_dir"], "best_model.pth"))
            print(f"  -> Saved best model (val acc: {val_acc:.4f})")

    with open(os.path.join(CONFIG["results_dir"], "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    plot_training(history)
    return history


def plot_training(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"], label="Validation")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax2.plot(history["train_acc"], label="Train")
    ax2.plot(history["val_acc"], label="Validation")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["results_dir"], "training_curves.png"), dpi=150)
    print(f"Training curves saved to {CONFIG['results_dir']}/training_curves.png")


def evaluate(model, test_loader):
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = validate(model, test_loader, criterion)

    print(f"\nTest Results:")
    print(f"  Loss:     {test_loss:.4f}")
    print(f"  Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)")

    model.eval()
    class_correct = [0] * CONFIG["num_classes"]
    class_total = [0] * CONFIG["num_classes"]
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(CONFIG["device"])
            labels = labels.to(CONFIG["device"])
            outputs = model(images)
            _, predicted = outputs.max(1)
            for i in range(labels.size(0)):
                label = labels[i].item()
                class_total[label] += 1
                if predicted[i] == label:
                    class_correct[label] += 1

    print(f"\nPer-class accuracy (lowest 5):")
    per_class = {i: class_correct[i] / class_total[i] if class_total[i] > 0 else 0
                 for i in range(CONFIG["num_classes"])}
    for cls, acc in sorted(per_class.items(), key=lambda x: x[1])[:5]:
        print(f"  Class {cls}: {acc:.4f} ({class_correct[cls]}/{class_total[cls]})")

    results = {"test_loss": test_loss, "test_accuracy": test_acc, "per_class": per_class}
    with open(os.path.join(CONFIG["results_dir"], "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.all:
        args.download = args.train = args.eval = True
    if not (args.download or args.train or args.eval):
        parser.print_help()
        return

    train_set, val_set, test_set = download_and_prepare()
    train_loader, val_loader, test_loader = get_dataloaders(train_set, val_set, test_set)

    if args.train:
        model = build_model()
        train(model, train_loader, val_loader)

    if args.eval:
        model = build_model()
        model.load_state_dict(torch.load(
            os.path.join(CONFIG["model_dir"], "best_model.pth"),
            map_location=CONFIG["device"]
        ))
        evaluate(model, test_loader)


if __name__ == "__main__":
    main()
