from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parent
MOTIFS = ['Kawung', 'Megamendung', 'Parang', 'Sekarjagad', 'Truntum']
SCENARIOS = {'S1': 'Tanpa augmentasi', 'S2': 'Augmentasi kecerahan',
             'S3': 'Augmentasi kontras', 'S4': 'Augmentasi gabungan'}
PREPARE = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_model(scenario):
    if scenario not in SCENARIOS:
        raise ValueError('Skenario tidak dikenal.')
    weights = torch.load(ROOT / 'models' / f'{scenario}.pt', map_location='cpu', weights_only=True)
    if weights['classes'] != MOTIFS or weights['scenario'] != scenario:
        raise ValueError('Identitas checkpoint berbeda dari konfigurasi aplikasi.')
    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(MOTIFS))
    model.load_state_dict(weights['model_state'])
    return model.eval()


def transform_image(image, operation, factor):
    if operation == 'Asli' or factor == 1:
        return image
    pixels = np.asarray(image, dtype=np.float32) / 255
    if operation == 'Kecerahan':
        pixels = pixels * factor
    elif operation == 'Kontras':
        mean = pixels.mean(axis=(0, 1), keepdims=True)
        pixels = (pixels - mean) * factor + mean
    else:
        raise ValueError('Perlakuan tidak dikenal.')
    return Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8))


@torch.inference_mode()
def predict(model, image):
    logits = model(PREPARE(image.convert('RGB')).unsqueeze(0))
    return torch.softmax(logits, dim=1)[0].tolist()
