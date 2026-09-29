import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken as t

class GPTDataset:
    def __init__(self, txt, tokenizer, maxlen, stride):
        self.context = []
        self.desired = []

        token_ids = tokenizer.encode(txt)

        for i in range(1, len(token_ids) - maxlen):
            context = token_ids[i: i + maxlen]
            desired = token_ids[i + 1: i + maxlen + 1]

            self.context.append(torch.tensor(context))
            self.desired.append(torch.tensor(desired))

    def __len__(self):
        return len(self.context)

    def __getitem__(self, key):
        return self.context[key], self.desired[key]

def create_dataloader(txt, batch_size=4, maxlen=256, stride=128, shuffle=True, drop_last=True, num_workers=0):
    tokenizer = t.get_encoding('gpt2')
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

    loader = create_dataloader(txt, batch_size=8, maxlen=8, stride=8)
    dataiter = iter(loader)

    firstitem = next(dataiter)

    print(firstitem)