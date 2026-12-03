
import torch
from transformers import GPT2Tokenizer
from model import GPTLanguageModel

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

model = GPTLanguageModel().to(device)

model.load_state_dict(
    torch.load("gpt_model.pth", map_location=device)
)

model.eval()

prompt = "bhavik"

tokens = tokenizer.encode(prompt)

context = torch.tensor(
    [tokens],
    dtype=torch.long,
    device=device
)

generated = model.generate(
    context,
    max_new_tokens=50
)

output = tokenizer.decode(generated[0].tolist())

print(output)
