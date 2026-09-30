import torch
import torch.nn as nn

class SelfAttentionV1(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.dout = dout
        self.W_key = nn.Parameter(torch.rand(din, dout))
        self.W_query = nn.Parameter(torch.rand(din, dout))
        self.W_value = nn.Parameter(torch.rand(din, dout))

    def forward(self, x):
        keys = x @ self.W_key
        query = x @ self.W_query
        value = x @ self.W_value

        attn_scores = query @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)

        con_vec = attn_weights @ value

        return con_vec

class SelfAttentionV2(nn.Module):
    def __init__(self, din, dout, qkv_bias=False):
        super().__init__()
        self.dout = dout
        self.W_key = nn.Linear(din, dout, bias=qkv_bias)
        self.W_query = nn.Linear(din, dout, bias=qkv_bias)
        self.W_value = nn.Linear(din, dout, bias=qkv_bias)

    def forward(self, x):
        keys = self.W_key(x)
        query = self.W_query(x)
        value = self.W_value(x)

        attn_scores = query @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)

        con_vec = attn_weights @ value

        return con_vec

class MaskedSelfAttention(nn.Module):
    def __init__(self, din, dout, qkv_bias=False):
        super().__init__()
        self.dout = dout
        self.W_key = nn.Linear(din, dout, bias=qkv_bias)
        self.W_value = nn.Linear(din, dout, bias=qkv_bias)
        self.W_query = nn.Linear(din, dout, bias=qkv_bias)

    def forward(self, x):
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.T

        context_len = attn_scores.shape[0]

        mask = torch.triu(torch.ones(context_len, context_len), diagonal=1)
        masked = attn_scores.masked_fill(mask.bool(), -torch.inf)

        attn_weights = torch.softmax(masked / keys.shape[0]**0.5, dim=-1)

        # print(attn_weights)

        con_vec = attn_weights @ values

        return con_vec

class MaskedDropoutSelfAttention(nn.Module):
    def __init__(self, din, dout, dropout=0.5, qkv_bias=False):
        super().__init__()
        self.dout = dout
        self.W_key = nn.Linear(din, dout, bias=qkv_bias)
        self.W_value = nn.Linear(din, dout, bias=qkv_bias)
        self.W_query = nn.Linear(din, dout, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.T

        context_len = attn_scores.shape[0]

        mask = torch.triu(torch.ones(context_len, context_len), diagonal=1)
        masked = attn_scores.masked_fill(mask.bool(), -torch.inf)

        attn_weights = torch.softmax(masked / keys.shape[0]**0.5, dim=-1)

        attn_weights = self.dropout(attn_weights)

        print(attn_weights)

        con_vec = attn_weights @ values

        return con_vec

class CasualAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, bias=False, dropout=0.5):
        super().__init__()
        self.d_out = d_out
        self.W_keys = nn.Linear(d_in, d_out, bias=bias)
        self.W_queries = nn.Linear(d_in, d_out, bias=bias)
        self.W_valuse = nn.Linear(d_in, d_out, bias=bias)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        B, n_tokens, d_in = x.shape

        keys = self.W_keys(x)
        queries = self.W_queries(x)
        values = self.W_valuse(x)

        attn_scores = queries @ keys.transpose(1, 2)

        attn_scores.masked_fill_(self.mask.bool()[:n_tokens, :n_tokens], -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)

        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values

        return context_vec

class MultiHeadAttentionV1(nn.Module):
    def __init__(self, d_in, d_out, context_length, heads, bias=False, dropout=0.5):
        super().__init__()

        self.heads = nn.ModuleList([CasualAttention(d_in, d_out, context_length, bias, dropout) for _ in range(heads)])

    def forward(self, x):

        return torch.cat([head(x) for head in self.heads], dim=-1)

class MultiHeadAttentionV2(nn.Module):
    def __init__(self, d_in, d_out, n_heads, context_length, bias=False, dropout=0.5):
        super().__init__()

        assert d_out % n_heads == 0, "d_out must be divisible by n_heads"

        self.d_out = d_out
        self.n_heads = n_heads
        self.head_d = d_out // n_heads

        self.W_keys = nn.Linear(d_in, d_out, bias)
        self.W_queries = nn.Linear(d_in, d_out, bias)
        self.W_values = nn.Linear(d_in, d_out, bias)

        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))

        self.dropout = nn.Dropout(dropout)

        self.out_proj = nn.Linear(d_out, d_out)

    def forward(self, x):
        b, n_tokens, d_in = x.shape

        keys = self.W_keys(x)
        queries = self.W_queries(x)
        values = self.W_values(x)

        keys = keys.view(b, n_tokens, self.n_heads, self.head_d)
        values = values.view(b, n_tokens, self.n_heads, self.head_d)
        queries = queries.view(b, n_tokens, self.n_heads, self.head_d)

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:n_tokens, :n_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)

        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2)

        context_vec = context_vec.contiguous().view(b, n_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec

if __name__ == '__main__':

    inputs = torch.tensor(
        [[0.43, 0.15, 0.89], # Your(x^1)
        [0.55, 0.87, 0.66], # journey(x^2)
        [0.57, 0.85, 0.64], # starts(x^3)
        [0.22, 0.58, 0.33], # with(x^4)
        [0.77, 0.25, 0.10], # one(x^5)
        [0.05, 0.80, 0.55]] # step(x^6)
    )

    # print('inputs')
    # print(inputs)

    # attn_scores = torch.empty(inputs.shape[0], inputs.shape[0])

    # print(inputs.shape)
    # print(attn_scores.shape)

    # print('attention scores before calcs')
    # print(attn_scores)

    # attn_scores = inputs @ inputs.T

    # print('attention scores after calc')
    # print(attn_scores)

    # attn_scores = torch.softmax(attn_scores, dim=-1)

    # print('attention score after softmax')
    # print(attn_scores)

    # context_vecs = attn_scores @ inputs

    # print('context vectors')
    # print(context_vecs)

    batch = torch.stack((inputs, inputs), dim=0)
    sa = MultiHeadAttentionV2(d_in=3, d_out=4, n_heads=2, context_length=batch.shape[1], dropout=0.5)

    print(sa(batch))