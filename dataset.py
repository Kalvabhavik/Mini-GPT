
import torch
from tokenizer import data

block_size = 6
batch_size = 4


split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]


def get_batch(split):

    source = train_data if split == "train" else val_data

   
    ix = torch.randint(0,
        len(source) - block_size - 1,
        (batch_size,)
    )

    x = torch.stack([
        source[i:i + block_size] for i in ix
    ])

    
    y = torch.stack([
        source[i + 1:i + block_size + 1] for i in ix
    ])

    return x, y
