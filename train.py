
import torch
from model import GPTLanguageModel
from dataset import get_batch
learning_rate = 3e-4
max_iters = 3000
eval_interval = 300
eval_iters = 50

device = "cuda" if torch.cuda.is_available() else "cpu"

model = GPTLanguageModel().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            x, y = get_batch(split)

            x = x.to(device)
            y = y.to(device)

            logits, loss = model(x, y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


for step in range(max_iters):

    if step % eval_interval == 0:

        losses = estimate_loss()

        print(
            f"Step {step}: "
            f"Train loss {losses['train']:.4f}, "
            f"Val loss {losses['val']:.4f}"
        )

    x, y = get_batch("train")

    x = x.to(device)
    y = y.to(device)

    logits, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()


torch.save(model.state_dict(), "gpt_model.pth")

print("Training complete!")
