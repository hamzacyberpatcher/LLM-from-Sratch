import argparse
import os
import tiktoken
import torch

from config import GPT_CONFIG_124M
from gpt import GPTModel
from simple_dataset import create_dataloader
from utils import *

def parse_args():
    parser = argparse.ArgumentParser(description="PyTorch GPT Model Training Script")
    
    parser.add_argument(
        "--output_model", 
        type=str, 
        default="model_checkpoint.pt", 
        help="Path or name to save the trained model output (e.g., 'gpt_v1.pt')"
    )

    parser.add_argument(
            "--train_text", 
            type=str, 
            default='the-verdict.txt', 
            help="Path or name of the txt file to train the model on"
        )
    
    parser.add_argument(
        "--save_optimizer", 
        action="store_true", 
        help="If set, the optimizer state dict will be saved alongside the model weights"
    )
    
    parser.add_argument(
        "--resume_from", 
        type=str, 
        default=None, 
        help="Path to an existing .pt file to load weights and resume training"
    )

    parser.add_argument(
        '--start_context',
        type=str,
        default='Every effort moves you',
        help='start context of the generated text after every epoch'
    )
    
    return parser.parse_args()

def main():
    args = parse_args()

    model = GPTModel(GPT_CONFIG_124M)
    tokenizer = tiktoken.get_encoding('gpt2')

    if os.path.exists(args.train_text):
        with open(args.train_text, 'r') as f:
            text_data = f.read()
    else:
        print(f'file {args.train_text} doesnot exist')
        return

    print(f'Using {args.train_text} to train the model')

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
    
    torch.manual_seed(123)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)

    start_epoch = 0
    if args.resume_from:
        if os.path.exists(args.resume_from):
            print(f"Loading checkpoint from: {args.resume_from}")
            checkpoint = torch.load(args.resume_from, map_location=device)
            
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
                if "optimizer_state_dict" in checkpoint and args.save_optimizer:
                    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                    print("Loaded optimizer parameters from checkpoint.")
                if "epoch" in checkpoint:
                    start_epoch = checkpoint["epoch"]
            else:
                model.load_state_dict(checkpoint)
        else:
            print(f"Warning: Checkpoint path '{args.resume_from}' not found. Training from scratch.")

    model.to(device)

    num_epochs = 10
    train_losses, val_losses, tokens_seen, lrs = train_model(
        model, train_loader, val_loader, optimizer, device, n_epochs=num_epochs,
        eval_freq=5, eval_iter=1, start_context="Every effort moves you",
        warmup_steps=10, initial_lr=1e-5, min_lr=1e-5
    )

    print(f"Saving training results to: {args.output_model}")
    if args.save_optimizer:
        torch.save({
            'epoch': start_epoch + num_epochs,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_losses': train_losses,
            'val_losses': val_losses
        }, args.output_model)
    else:
        torch.save(model.state_dict(), args.output_model)

if __name__ == "__main__":
    main()
