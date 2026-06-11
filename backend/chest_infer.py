import sys
import torch
import torchxrayvision as xrv
import torchvision.transforms as transforms
from PIL import Image
import numpy as np


def load_model():
    model = xrv.models.DenseNet(weights="densenet121-res224-chex")
    model.eval()
    return model


def preprocess_image(image_path):
    img = Image.open(image_path).convert("L")
    img = np.array(img)

    img = xrv.datasets.normalize(img, 255)

    img = img[None, :, :]

    transform = transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224),
    ])

    img = transform(img)
    img = torch.from_numpy(img).unsqueeze(0)

    return img


def run_inference(model, image_tensor):
    with torch.no_grad():
        outputs = model(image_tensor)
    return outputs[0].cpu().numpy()


def main():
    if len(sys.argv) != 2:
        print("Usage: python3 chest_infer.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    model = load_model()
    image_tensor = preprocess_image(image_path)
    preds = run_inference(model, image_tensor)

    results = dict(zip(model.pathologies, preds))

    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)

    print("\nTop Predictions:\n")
    for pathology, score in sorted_results[:5]:
        print(f"{pathology}: {score:.4f}")


if __name__ == "__main__":
    main()