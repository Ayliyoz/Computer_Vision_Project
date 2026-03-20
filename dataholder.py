import os
from torch.utils.data import Dataset
from torch import tensor, float32
from PIL import Image

class DataHolder(Dataset):
    def __init__(self, image_dir, label_map, transform=None):
        self.image_dir = image_dir
        self.image_names = list(label_map.keys())
        self.label_map = label_map
        self.transform = transform

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        name = self.image_names[idx]
        path = os.path.join(self.image_dir, name)

        img = Image.open(path).convert("RGB")
        label = self.label_map[name]

        if self.transform:
            img = self.transform(img)

        return img, tensor(int(label), dtype=float32)