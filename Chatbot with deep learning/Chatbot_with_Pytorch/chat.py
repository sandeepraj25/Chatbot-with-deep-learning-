"""
Interactive Chat Interface for Chatbot_with_Pytorch
Author: Sandeep Raj
"""

import argparse
import json
import random
import os
import sys
import torch

from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

# Ensure UTF-8 output encoding across platforms
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# ANSI escape codes for modern terminal formatting
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
MAGENTA = "\033[95m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"


def load_model(model_path: str, device: torch.device):
    if not os.path.exists(model_path):
        print(f"{RED}[Error] Model file '{model_path}' not found! Please run 'python train.py' first.{RESET}")
        sys.exit(1)

    data = torch.load(model_path, map_location=device)
    input_size = data["input_size"]
    hidden_size = data["hidden_size"]
    output_size = data["output_size"]
    dropout_rate = data.get("dropout_rate", 0.0)
    all_words = data["all_words"]
    tags = data["tags"]
    model_state = data["model_state"]

    model = NeuralNet(input_size, hidden_size, output_size, dropout_rate=dropout_rate).to(device)
    model.load_state_dict(model_state)
    model.eval()

    return model, all_words, tags


def get_response(
    sentence: str,
    model: NeuralNet,
    all_words: list[str],
    tags: list[str],
    intents: dict,
    device: torch.device,
    threshold: float = 0.70
) -> tuple[str, str, float]:
    tokens = tokenize(sentence)
    X = bag_of_words(tokens, all_words)
    X = X.reshape(1, X.shape[0])
    X = torch.from_numpy(X).to(device)

    output = model(X)
    probs = torch.softmax(output, dim=1)
    prob, predicted = torch.max(probs, dim=1)

    tag = tags[predicted.item()]
    confidence = prob.item()

    if confidence > threshold:
        for intent in intents["intents"]:
            if intent["tag"] == tag:
                return random.choice(intent["responses"]), tag, confidence
    else:
        return "I'm not completely sure I understood that. Could you rephrase or ask something else?", "unknown", confidence


def start_chat(
    model_file: str = "data.pth",
    intents_file: str = "intents.json",
    bot_name: str = "Chatbot_with_Pytorch",
    threshold: float = 0.70,
    verbose: bool = False
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(intents_file, 'r', encoding='utf-8') as f:
        intents = json.load(f)

    model, all_words, tags = load_model(model_file, device)

    print(f"{CYAN}{BOLD}================================================================{RESET}")
    print(f"{CYAN}{BOLD}                Chatbot_with_Pytorch                           {RESET}")
    print(f"{CYAN}{BOLD}                Author: Sandeep Raj                            {RESET}")
    print(f"{CYAN}{BOLD}================================================================{RESET}")
    print(f"{GREEN}[*] Model loaded successfully from {model_file} on {device}{RESET}")
    print(f"{YELLOW}[*] Commands: Type {BOLD}'/help'{RESET}{YELLOW} for options or {BOLD}'quit'{RESET}{YELLOW} to exit.{RESET}\n")

    while True:
        try:
            user_input = input(f"{BOLD}You > {RESET}").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{CYAN}{bot_name} > Goodbye! Have a great day.{RESET}")
            break

        if not user_input:
            continue

        if user_input.lower() in ["quit", "exit", ":q"]:
            print(f"{CYAN}{bot_name} > Goodbye! Have a wonderful day!{RESET}")
            break

        if user_input.lower() == "/help":
            print(f"{MAGENTA}{BOLD}\n--- Available Commands ---{RESET}")
            print(f"  {BOLD}/help{RESET}     - Show this help menu")
            print(f"  {BOLD}/tags{RESET}     - List all recognizable intent tags")
            print(f"  {BOLD}/info{RESET}     - View project & model information")
            print(f"  {BOLD}/verbose{RESET}  - Toggle confidence score visibility")
            print(f"  {BOLD}quit{RESET}      - Exit chat session\n")
            continue

        if user_input.lower() == "/tags":
            print(f"{MAGENTA}{BOLD}[*] Intent Tags ({len(tags)}):{RESET} {', '.join(tags)}\n")
            continue

        if user_input.lower() == "/info":
            print(f"{MAGENTA}{BOLD}\n--- Model Information ---{RESET}")
            print(f"  Project : Chatbot_with_Pytorch")
            print(f"  Author  : Sandeep Raj")
            print(f"  Backend : PyTorch Neural Network (MLP)")
            print(f"  Classes : {len(tags)}")
            print(f"  Vocab   : {len(all_words)} unique stemmed words\n")
            continue

        if user_input.lower() == "/verbose":
            verbose = not verbose
            print(f"{YELLOW}[*] Verbose mode is now: {'ON' if verbose else 'OFF'}{RESET}\n")
            continue

        response, tag, confidence = get_response(
            user_input, model, all_words, tags, intents, device, threshold
        )

        if verbose:
            print(f"{YELLOW}[Tag: {tag} | Confidence: {confidence * 100:.1f}%]{RESET}")

        print(f"{CYAN}{BOLD}{bot_name} >{RESET} {response}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chatbot_with_Pytorch Interactive Assistant")
    parser.add_argument("--model", type=str, default="data.pth", help="Path to saved model checkpoint")
    parser.add_argument("--intents", type=str, default="intents.json", help="Path to intents JSON file")
    parser.add_argument("--bot-name", type=str, default="Chatbot_with_Pytorch", help="Custom bot name")
    parser.add_argument("--threshold", type=float, default=0.70, help="Confidence threshold (0.0 to 1.0)")
    parser.add_argument("--verbose", action="store_true", help="Display intent and confidence breakdown")

    args = parser.parse_args()

    start_chat(
        model_file=args.model,
        intents_file=args.intents,
        bot_name=args.bot_name,
        threshold=args.threshold,
        verbose=args.verbose
    )