from flask import Flask, request, jsonify
import torch
import torch.nn as nn

app = Flask(__name__)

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

model = SentimentNLP(len(vocab), 8)
model.load_state_dict(torch.load("sentiment_model.pth", weights_only=True))
model.eval()

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")
    tensor_in = torch.tensor([encode_text(text)])
    with torch.no_grad():
        output = model(tensor_in)
        pred_idx = torch.argmax(output, dim=1).item()
    labels = ["Negative", "Positive"]
    return jsonify({"input_text": text, "sentiment": labels[pred_idx]})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
