import argparse
import os
import torch
import tiktoken

from gpt import GPTModel
from config import GPT_CONFIG_124M
from utils import generate_and_print_sample

def main():
    parser = argparse.ArgumentParser(description="PyTorch GPT Model Generating Script")
    parser.add_argument("filename", type=str, help="The name of the model to process")
    args = parser.parse_args()

    if not os.path.exists(args.filename):
        print('Model doesnot exist')
        return

    model = GPTModel(GPT_CONFIG_124M)
    tokenizer = tiktoken.get_encoding('gpt2')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(args.filename, map_location=device)
                
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    start_context = input('Input: ')

    print('Output: ')

    generate_and_print_sample(model, tokenizer, device, start_context=start_context, max_new_tokens=30)


if __name__ == '__main__':
    main()