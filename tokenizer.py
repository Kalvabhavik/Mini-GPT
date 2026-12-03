import torch
from transformers import GPT2Tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()
tokens = tokenizer.encode(text)
data = torch.tensor(tokens, dtype=torch.long)
print("Total tokens:", len(tokens))
print("Tensor shape:", data.shape)
print(tokenizer.decode(tokens))