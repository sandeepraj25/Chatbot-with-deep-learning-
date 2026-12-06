"""
Training Pipeline for Chatbot_with_Pytorch
Author: Sandeep Raj
"""

import argparse
import json
import os
import random
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from nltk_utils import bag_of_words, tokenize, stem
from model import NeuralNet

# Ensure UTF-8 output encoding across platforms
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ChatDataset(Dataset):
    def __init__(self, x_data, y_data):
        self.n_samples = len(x_data)
        self.x_data = x_data
        self.y_data = y_data

    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.n_samples


def train(
    intents_file: str = 'intents.json',
    output_model_file: str = 'data.pth',
    num_epochs: int = 1000,
    batch_size: int = 8,
    learning_rate: float = 0.001,
    hidden_size: int = 16,
    dropout_rate: float = 0.05,
    seed: int = 42
):
    set_seed(seed)

    print("=" * 60)
    print(" [*] Chatbot Deep Learning Pytorch | Model Training Pipeline")
    print(" [*] Author: Sandeep Raj")
    print("=" * 60)

    # 1. Load Dataset
    with open(intents_file, 'r', encoding='utf-8') as f:
        intents = json.load(f)

    all_words = []
    tags = []
    xy = []

    for intent in intents['intents']:
        tag = intent['tag']
        if tag not in tags:
            tags.append(tag)
        for pattern in intent['patterns']:
            w = tokenize(pattern)
            all_words.extend(w)
            xy.append((w, tag))

    ignore_words = ['?', '.', '!', ',', ';', ':', '-', '_']
    all_words = [stem(w) for w in all_words if w not in ignore_words]
    all_words = sorted(set(all_words))
    tags = sorted(set(tags))

    print(f"[*] Total Patterns: {len(xy)}")
    print(f"[*] Total Classes / Tags ({len(tags)}): {tags}")
    print(f"[*] Unique Stemmed Vocabulary Size: {len(all_words)}")

    # 2. Create Training Data
    X_train = []
    y_train = []
    for (pattern_sentence, tag) in xy:
        bag = bag_of_words(pattern_sentence, all_words)
        X_train.append(bag)
        label = tags.index(tag)
        y_train.append(label)

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    input_size = len(X_train[0])
    output_size = len(tags)

    print(f"[*] Input Dimensions : {input_size}")
    print(f"[*] Hidden Layer Size: {hidden_size}")
    print(f"[*] Output Classes   : {output_size}")

    # 3. DataLoader & Device Setup
    dataset = ChatDataset(X_train, y_train)
    train_loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Training on Device: {device}")

    # 4. Model, Loss, Optimizer
    model = NeuralNet(input_size, hidden_size, output_size, dropout_rate=dropout_rate).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # 5. Training Loop
    print("\n[*] Starting Training Loop...")
    model.train()
    for epoch in range(num_epochs):
        for words, labels in train_loader:
            words = words.to(device)
            labels = labels.to(dtype=torch.long).to(device)

            outputs = model(words)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"    Epoch [{epoch + 1:4d}/{num_epochs}]  |  Loss: {loss.item():.6f}")

    print(f"\n[+] Final Loss: {loss.item():.6f}")

    # 6. Save Model Checkpoint
    model_data = {
        "model_state": model.state_dict(),
        "input_size": input_size,
        "hidden_size": hidden_size,
        "output_size": output_size,
        "dropout_rate": dropout_rate,
        "all_words": all_words,
        "tags": tags,
        "author": "Sandeep Raj",
        "project": "Chatbot_with_Deep Learning"
    }

    torch.save(model_data, output_model_file)
    print(f"[+] Model successfully saved to: {output_model_file}")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Chatbot_with_Pytorch Intent Classification Model")
    parser.add_argument('--intents', type=str, default='intents.json', help="Path to intents JSON file")
    parser.add_argument('--output', type=str, default='data.pth', help="Output checkpoint file")
    parser.add_argument('--epochs', type=int, default=1000, help="Number of training epochs")
    parser.add_argument('--batch-size', type=int, default=8, help="Mini-batch size")
    parser.add_argument('--lr', type=float, default=0.001, help="Learning rate")
    parser.add_argument('--hidden-size', type=int, default=16, help="Hidden units per layer")
    parser.add_argument('--dropout', type=float, default=0.05, help="Dropout regularization probability")
    parser.add_argument('--seed', type=int, default=42, help="Random seed for reproducibility")

    args = parser.parse_args()

    train(
        intents_file=args.intents,
        output_model_file=args.output,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        hidden_size=args.hidden_size,
        dropout_rate=args.dropout,
        seed=args.seed
    )
