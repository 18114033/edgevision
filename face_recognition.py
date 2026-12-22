"""Real MTCNN detection and FaceNet embedding recognition shared by all stages."""

from __future__ import annotations

import argparse
import io
import json
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _models():
    import torch
    from facenet_pytorch import InceptionResnetV1, MTCNN

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    detector = MTCNN(image_size=160, margin=20, min_face_size=20, keep_all=True, device=device)
    embedder = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    return torch, device, detector, embedder


def _open_image(image_bytes: bytes):
    from PIL import Image

    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def detect_faces(image_bytes: bytes) -> tuple[int, float]:
    torch, _device, detector, _embedder = _models()
    with torch.inference_mode():
        _boxes, probabilities = detector.detect(_open_image(image_bytes))
    if probabilities is None:
        return 0, 0.0
    valid = [float(value) for value in probabilities if value is not None]
    return len(valid), max(valid, default=0.0)


@lru_cache(maxsize=1)
def _gallery():
    torch, device, _detector, _embedder = _models()
    gallery_path = Path(os.environ["GALLERY_PATH"])
    try:
        embeddings, names = torch.load(gallery_path, map_location=device, weights_only=False)
    except TypeError:
        embeddings, names = torch.load(gallery_path, map_location=device)
    matrix = torch.cat([item.reshape(1, -1) for item in embeddings]).to(device)
    return matrix, list(names)


def recognize(image_bytes: bytes) -> dict:
    torch, device, detector, embedder = _models()
    with torch.inference_mode():
        faces, probabilities = detector(_open_image(image_bytes), return_prob=True)
        if faces is None:
            return {"identity": "unknown", "confidence": 0.0, "faces": 0, "distance": None}
        if faces.ndim == 3:
            faces = faces.unsqueeze(0)
        embeddings = embedder(faces.to(device))
        gallery, names = _gallery()
        distances = torch.cdist(embeddings, gallery)
        best_distance, best_index = distances.min(dim=1)

    face_index = int(best_distance.argmin())
    distance = float(best_distance[face_index])
    threshold = float(os.getenv("MATCH_THRESHOLD", "0.9"))
    identity = names[int(best_index[face_index])] if distance <= threshold else "unknown"
    detector_probability = float(probabilities[face_index]) if probabilities is not None else 0.0
    confidence = 0.0 if identity == "unknown" else detector_probability * max(0.0, 1.0 - distance / threshold)
    return {
        "identity": identity,
        "confidence": round(confidence, 4),
        "faces": len(embeddings),
        "distance": round(distance, 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    args = parser.parse_args()
    print(json.dumps(recognize(Path(args.image).read_bytes()), indent=2))
