import base64
import io
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "digit_cnn.pt"


class DigitCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


app = FastAPI(title="Handwritten Digit Recognizer API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

preprocess = transforms.Compose(
    [
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ]
)


class DrawRequest(BaseModel):
    image_data: str  # Data URL from HTML canvas (data:image/png;base64,...)


def get_model() -> tuple[DigitCNN, float]:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=500, detail="Run python backend/train_mnist.py first.")
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = DigitCNN()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["accuracy"]


@app.get("/metrics")
def metrics():
    _, accuracy = get_model()
    return {"test_accuracy": accuracy}


@app.post("/predict")
def predict_digit(req: DrawRequest):
    model, _ = get_model()
    encoded = req.image_data.split(",", 1)[-1]
    img = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("L")
    tensor = preprocess(img).unsqueeze(0)  # Shape: [1, 1, 28, 28]

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]

    pred_digit = int(probs.argmax().item())
    return {
        "digit": pred_digit,
        "confidence": round(float(probs[pred_digit].item()), 4),
        "probabilities": [round(float(p.item()), 4) for p in probs],
    }