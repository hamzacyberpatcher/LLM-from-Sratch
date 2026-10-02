import torch
import torch.nn as nn


class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.tok_emb = nn.Embedding(cfg['vocab_size'], cfg['emb_dim'])
        self.pos_emb = nn.Embedding(cfg['vocab_size'], cfg['emb_dim'])
        self.drop_emb = nn.Dropout(cfg['dropout'])

        self.trf_blocks = nn.Sequential(
            *[DummyTransformer(cfg) for _ in range(cfg['n_heads'])]
        )

        self.final_norm = DummyLayerNorm(cfg['emb_dim'])
        self.out_head = nn.Linear(cfg['emb_dim'], cfg['vocab_size'], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape

        tok_embds = self.tok_emb(in_idx)
        pos_embds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))

        x = tok_embds + pos_embds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)

        return logits



class DummyTransformer(nn.Module):
    def __init__(self, cfg):
        pass

    def forward(self, x):
        pass

class DummyLayerNorm(nn.Module):
    def __init__(self, norm_shape, eps=1e-5):
        pass

    def forawrd(self, x):
        pass