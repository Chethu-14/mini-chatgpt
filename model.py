
import torch
import torch.nn as nn
import torch.nn.functional as F

# Model configuration
n_embd = 96
n_head = 4
n_layer = 3
block_size = 128
dropout = 0.1


# One attention head
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        key = self.key(x)
        query = self.query(x)

        # Calculate attention scores
        weights = query @ key.transpose(-2, -1)
        weights = weights * (key.shape[-1] ** -0.5)

        # Prevent looking at future characters
        weights = weights.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        value = self.value(x)

        output = weights @ value

        return output


# Multiple attention heads
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()

        self.heads = nn.ModuleList([
            Head(head_size) for _ in range(num_heads)
        ])

        self.projection = nn.Linear(
            num_heads * head_size, n_embd
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        output = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        output = self.projection(output)
        return self.dropout(output)


# Feed-forward network
class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)


# Transformer block
class Block(nn.Module):
    def __init__(self):
        super().__init__()

        head_size = n_embd // n_head

        self.attention = MultiHeadAttention(
            n_head, head_size
        )

        self.feed_forward = FeedForward()

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # Residual connections
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))

        return x


# Complete GPT model
class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size, n_embd
        )

        self.position_embedding = nn.Embedding(
            block_size, n_embd
        )

        self.blocks = nn.Sequential(
            *[Block() for _ in range(n_layer)]
        )

        self.final_norm = nn.LayerNorm(n_embd)

        self.output_layer = nn.Linear(
            n_embd, vocab_size
        )

    def forward(self, index, targets=None):
        B, T = index.shape

        token_emb = self.token_embedding(index)

        positions = torch.arange(
            T, device=index.device
        )

        position_emb = self.position_embedding(positions)

        x = token_emb + position_emb

        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.output_layer(x)

        loss = None

        if targets is not None:
            B, T, C = logits.shape

            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, index, max_new_tokens):
        for _ in range(max_new_tokens):

            # Keep only the latest context
            index_condition = index[:, -block_size:]

            logits, loss = self(index_condition)

            # Use the last position's prediction
            logits = logits[:, -1, :]

            probabilities = F.softmax(logits, dim=-1)

            # Sample next character
            next_index = torch.multinomial(
                probabilities, num_samples=1
            )

            index = torch.cat(
                (index, next_index), dim=1
            )

        return index
