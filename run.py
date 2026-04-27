import torch
import torch.nn.functional as F
from tokenizers import ByteLevelBPETokenizer
from model import TinyLLM

# Load model
print("Loading model...")
checkpoint = torch.load("tiny_llm.pt", map_location="cpu")
config = checkpoint["config"]
model = TinyLLM(config)
model.load_state_dict(checkpoint["model_state"])
model.eval()

max_seq_len = config["max_seq_len"]

# Load tokenizer
tokenizer = ByteLevelBPETokenizer(
    "tokenizer/vocab.json",
    "tokenizer/merges.txt"
)

print("Model ready!\n")

def generate(prompt, max_new=200, temperature=0.8):
    ids = tokenizer.encode(prompt).ids
    x = torch.tensor([ids])
    with torch.no_grad():
        for _ in range(max_new):
            x_input = x[:, -max_seq_len:]  # truncate to max_seq_len
            logits = model(x_input)[:, -1, :] / temperature
            next_id = torch.multinomial(F.softmax(logits, dim=-1), 1)
            x = torch.cat([x, next_id], dim=1)
    return tokenizer.decode(x[0].tolist())

# Chat loop
print("Type a prompt and press Enter. Ctrl+C to quit.\n")
while True:
    prompt = input("You: ")
    if not prompt.strip():
        continue
    output = generate(prompt)
    print(f"\nModel: {output}\n")
