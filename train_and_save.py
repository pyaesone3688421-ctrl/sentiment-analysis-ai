import torch
import torch.nn as nn
import torch.optim as optim

vocab = {"<PAD>": 0, "love": 1, "good": 2, "great": 3, "bad": 4, "hate": 5, "terrible": 6, "movie": 7}

def encode_text(sentence, max_len=3):
    words = sentence.lower().split()
    ids = [vocab.get(w, 0) for w in words]
    while len(ids) < max_len:
        ids.append(0)
    return ids[:max_len]

class SentimentNLP(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.fc = nn.Linear(embed_dim, 2)

    def forward(self, x):
        return self.fc(self.embedding(x).mean(dim=1))

sentences = ["love good movie", "great movie", "bad terrible movie", "hate bad movie"]
X = torch.tensor([encode_text(s) for s in sentences])
y = torch.tensor([1, 1, 0, 0])

model = SentimentNLP(len(vocab), 8)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.05)

for epoch in range(200):
    loss = criterion(model(X), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

torch.save(model.state_dict(), "sentiment_model.pth")
print("Model weights saved successfully to sentiment_model.pth!")
