import matplotlib
matplotlib.use('Agg')  # Use a headless backend (no Tkinter required)
import matplotlib.pyplot as plt
import os
import json

# --------------------------------------------------------
# Paths
# --------------------------------------------------------
SAVE_DIR = "ocr_crnn_artifacts"
LOG_FILE = os.path.join(SAVE_DIR, "training_log.json")

# --------------------------------------------------------
# Load data
# --------------------------------------------------------
if not os.path.exists(LOG_FILE):
    raise FileNotFoundError(f"❌ Log file not found: {LOG_FILE}")

with open(LOG_FILE, "r") as f:
    history = json.load(f)

epochs = history["epoch"]
train_loss = history["train_loss"]
val_seq_acc = history["val_seq_acc"]
val_char_acc = history["val_char_acc"]

# --------------------------------------------------------
# Plot graphs
# --------------------------------------------------------
plt.figure(figsize=(10, 4))

# 1️⃣ Epoch vs Train Loss
plt.subplot(1, 2, 1)
plt.plot(epochs, train_loss, marker='o', color='tab:blue', linewidth=2)
plt.title("Epoch vs Train Loss")
plt.xlabel("Epoch")
plt.ylabel("CTC Loss")
plt.grid(True)

# 2️⃣ Epoch vs Validation Accuracy
plt.subplot(1, 2, 2)
plt.plot(epochs, val_seq_acc, marker='o', label="Seq Accuracy", color='tab:orange', linewidth=2)
plt.plot(epochs, val_char_acc, marker='s', label="Char Accuracy", color='tab:green', linewidth=2)
plt.title("Epoch vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

plt.tight_layout()

# --------------------------------------------------------
# Save figure to artifacts folder
# --------------------------------------------------------
output_path = os.path.join(SAVE_DIR, "training_plot.png")
plt.savefig(output_path)
print(f"✅ Training metrics plot saved successfully at:\n{output_path}")
