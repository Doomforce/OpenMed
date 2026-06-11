import os
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


class MURADataset(Dataset):

    def __init__(self, root_dir, image_paths_file):

        self.root_dir = root_dir

        with open(image_paths_file, "r") as f:
            self.image_paths = [line.strip() for line in f.readlines()]

        self.transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5],
                std=[0.5]
            )
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):

        relative_path = self.image_paths[idx]

        full_path = os.path.join(
            self.root_dir,
            relative_path
        )

        image = Image.open(full_path).convert("L")

        image = self.transform(image)

        # positive = abnormal
        if "positive" in relative_path:
            label = 1
        else:
            label = 0

        label = torch.tensor(label, dtype=torch.float32)

        return image, label