from gpt import GPTModel
from config import GPT_CONFIG_124M
from utils import *
from simple_dataset import create_dataloader

import tiktoken

model = GPTModel(GPT_CONFIG_124M)
tokenizer = tiktoken.get_encoding('gpt2')

file_path = 'the-verdict.txt'

with open(file_path, 'r') as f:
    text_data = f.read()

train_ratio = 0.9
split_idx = int(len(text_data) * train_ratio)
train_data = text_data[:split_idx]
val_data = text_data[split_idx:]

train_loader = create_dataloader(
    txt=train_data,
    batch_size=2,
    maxlen=GPT_CONFIG_124M['context_length'],
    stride=GPT_CONFIG_124M['context_length'],
    shuffle=True,
    drop_last=True,
    num_workers=0
)

val_loader = create_dataloader(
    txt=val_data,
    batch_size=2,
    maxlen=GPT_CONFIG_124M['context_length'],
    stride=GPT_CONFIG_124M['context_length'],
    shuffle=False,
    drop_last=False,
    num_workers=0
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

torch.manual_seed(123)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1) #A
num_epochs = 10
train_losses, val_losses, tokens_seen = train_model_simple(
    model, train_loader, val_loader, optimizer, device,
    num_epochs=num_epochs, eval_freq=5, eval_iter=1,
    start_context="Every effort moves you", tokenizer=tokenizer
)