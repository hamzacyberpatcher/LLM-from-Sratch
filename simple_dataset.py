import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken

class GPTDataset:
    def __init__(self, txt, tokenizer, maxlen, stride):
        self.context = []
        self.desired = []

        token_ids = tokenizer.encode(txt)

        for i in range(0, len(token_ids) - maxlen, stride):
            context = token_ids[i: i + maxlen]
            desired = token_ids[i + 1: i + maxlen + 1]

            self.context.append(torch.tensor(context))
            self.desired.append(torch.tensor(desired))

    def __len__(self):
        return len(self.context)

    def __getitem__(self, key):
        return self.context[key], self.desired[key]

def create_dataloader(txt, batch_size=4, maxlen=256, stride=128, shuffle=True, drop_last=True, num_workers=0):
    tokenizer = tiktoken.get_encoding('gpt2')
    dataset = GPTDataset(txt, tokenizer=tokenizer, maxlen=maxlen, stride=stride)

    loader = DataLoader(dataset,
                        batch_size=batch_size,
                        shuffle=shuffle,
                        num_workers=num_workers,
                        drop_last=drop_last)

    return loader

if __name__ == "__main__":

    with open('the-verdict.txt', 'r') as f:
        txt = f.read()

    maxlen = 4
    loader = create_dataloader(txt, batch_size=8, maxlen=maxlen, stride=maxlen)
    dataiter = iter(loader)

    context, desired = next(dataiter)

    # print("context:")
    # print(context)

    # print(f"context shape: {context.shape}")

    vocab_size = 50257
    output_dim = 256

    token_embeddings_layer = torch.nn.Embedding(vocab_size, output_dim)

    token_embeddings = token_embeddings_layer(context)

    context_length = maxlen
    pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
    pos_embeddings = pos_embedding_layer(torch.tensor(range(0, context_length)))


    input_embeddings = token_embeddings + pos_embeddings

    print(input_embeddings.shape)

