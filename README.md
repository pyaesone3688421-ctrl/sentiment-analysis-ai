# PyTorch Sentiment Analysis AI & REST API

An end-to-end Deep Learning Natural Language Processing (NLP) project built and deployed using PyTorch and Flask.

## Features
- **Custom Neural Network:** Built with `torch.nn.Embedding` and Linear layers to classify text into Positive or Negative sentiments.
- **Model Serialization:** Trained model weights saved via PyTorch `state_dict` (`sentiment_model.pth`).
- **Production REST API:** Served via a Flask web server accepting JSON POST requests and returning real-time predictions.

## How to Run
1. Train and save the model:
   `python train_and_save.py`
2. Start the API server:
   `python api_server.py`
3. Test with curl:
   `curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{"text": "love great movie"}'`
