"""
Desktop GUI Interface for Chatbot_with_Pytorch
Author: Sandeep Raj
"""

import tkinter as tk
from tkinter import ttk
import json
import torch

from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

# Theme Colors
BG_GRAY = "#1E1E2E"
BG_COLOR = "#181825"
TEXT_COLOR = "#CDD6F4"
ACCENT_COLOR = "#89B4FA"
USER_BG = "#313244"
BOT_BG = "#45475A"
FONT = ("Segoe UI", 12)
FONT_BOLD = ("Segoe UI", 12, "bold")
FONT_TITLE = ("Segoe UI", 14, "bold")


class ChatApplication:
    def __init__(self):
        self.window = tk.Tk()
        self._setup_main_window()
        self._load_model()

    def _setup_main_window(self):
        self.window.title("Chatbot_with_Pytorch | By Sandeep Raj")
        self.window.resizable(width=True, height=True)
        self.window.geometry("540x650")
        self.window.configure(bg=BG_COLOR)

        # Head label
        head_label = tk.Label(
            self.window,
            bg=BG_COLOR,
            fg=ACCENT_COLOR,
            text="⚡ Chatbot_with_Pytorch ⚡\nCreated by Sandeep Raj",
            font=FONT_TITLE,
            pady=10
        )
        head_label.place(relwidth=1)

        # Divider
        line = tk.Label(self.window, width=450, bg=USER_BG)
        line.place(relwidth=1, rely=0.09, relheight=0.005)

        # Text display area
        self.text_widget = tk.Text(
            self.window,
            width=20,
            height=2,
            bg=BG_GRAY,
            fg=TEXT_COLOR,
            font=FONT,
            padx=12,
            pady=12,
            wrap=tk.WORD,
            cursor="arrow",
            state=tk.DISABLED
        )
        self.text_widget.place(relheight=0.765, relwidth=1, rely=0.1)

        # Scrollbar
        scrollbar = ttk.Scrollbar(self.text_widget)
        scrollbar.place(relheight=1, relx=0.974)
        scrollbar.configure(command=self.text_widget.yview)
        self.text_widget.configure(yscrollcommand=scrollbar.set)

        # Bottom container for input
        bottom_label = tk.Label(self.window, bg=BG_COLOR, height=70)
        bottom_label.place(relwidth=1, rely=0.865)

        # Message entry box
        self.msg_entry = tk.Entry(
            bottom_label,
            bg=USER_BG,
            fg=TEXT_COLOR,
            insertbackground="white",
            font=FONT,
            relief=tk.FLAT
        )
        self.msg_entry.place(relwidth=0.74, relheight=0.06, rely=0.015, relx=0.02)
        self.msg_entry.focus()
        self.msg_entry.bind("<Return>", self._on_enter_pressed)

        # Send button
        send_button = tk.Button(
            bottom_label,
            text="Send ➤",
            font=FONT_BOLD,
            bg=ACCENT_COLOR,
            fg="#11111B",
            activebackground="#B4BEFE",
            relief=tk.FLAT,
            command=lambda: self._on_enter_pressed(None)
        )
        send_button.place(relwidth=0.20, relheight=0.06, rely=0.015, relx=0.78)

    def _load_model(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        with open('intents.json', 'r', encoding='utf-8') as f:
            self.intents = json.load(f)

        data = torch.load('data.pth', map_location=self.device)
        self.input_size = data["input_size"]
        self.hidden_size = data["hidden_size"]
        self.output_size = data["output_size"]
        dropout_rate = data.get("dropout_rate", 0.0)
        self.all_words = data["all_words"]
        self.tags = data["tags"]
        model_state = data["model_state"]

        self.model = NeuralNet(
            self.input_size, self.hidden_size, self.output_size, dropout_rate=dropout_rate
        ).to(self.device)
        self.model.load_state_dict(model_state)
        self.model.eval()

        # Display initial welcome message
        self._insert_bot_message("Hello! Welcome to Chatbot_with_Pytorch. How can I help you today?")

    def _on_enter_pressed(self, event):
        msg = self.msg_entry.get().strip()
        if msg:
            self._insert_user_message(msg)
            self.msg_entry.delete(0, tk.END)
            self._generate_reply(msg)

    def _insert_user_message(self, msg: str):
        self.text_widget.configure(state=tk.NORMAL)
        self.text_widget.insert(tk.END, f"\nYou: {msg}\n")
        self.text_widget.configure(state=tk.DISABLED)
        self.text_widget.see(tk.END)

    def _insert_bot_message(self, msg: str):
        self.text_widget.configure(state=tk.NORMAL)
        self.text_widget.insert(tk.END, f"Chatbot: {msg}\n")
        self.text_widget.configure(state=tk.DISABLED)
        self.text_widget.see(tk.END)

    def _generate_reply(self, sentence: str):
        tokens = tokenize(sentence)
        X = bag_of_words(tokens, self.all_words)
        X = X.reshape(1, X.shape[0])
        X = torch.from_numpy(X).to(self.device)

        output = self.model(X)
        probs = torch.softmax(output, dim=1)
        prob, predicted = torch.max(probs, dim=1)
        tag = self.tags[predicted.item()]

        if prob.item() > 0.70:
            import random
            for intent in self.intents["intents"]:
                if tag == intent["tag"]:
                    reply = random.choice(intent["responses"])
                    self._insert_bot_message(reply)
                    return
        self._insert_bot_message("I'm not completely sure I understood that. Could you please rephrase?")

    def run(self):
        self.window.mainloop()


if __name__ == "__main__":
    app = ChatApplication()
    app.run()
