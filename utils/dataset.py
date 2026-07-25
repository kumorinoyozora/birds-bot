import os
import pickle
from PIL import Image

import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2

from config import Config


CLASSES_PATH = Config.CLASSES_PATH


class BirdsDataset(Dataset):
    def __init__(self, root_dir: str, transform=None, min_samples: int=0):
        if not isinstance(min_samples, int) or min_samples < 0:
            raise ValueError("min_samples should be >= 0")

        self.root_dir = os.path.abspath(root_dir)
        self.transform = transform
        self.image_paths = list()
        self.labels = list()
        self.classes = sorted([
            cls_name for cls_name in os.listdir(root_dir) 
            if len(os.listdir(os.path.join(self.root_dir, cls_name))) >= min_samples
        ])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        # исходную иерархию "класс -> изображения" вытягиваем в "изображение - метка"
        for class_name in self.classes:
            class_dir = os.path.join(self.root_dir, class_name)
            for img_name in os.listdir(class_dir):
                if img_name.endswith((".jpg", ".png")):
                    self.image_paths.append(os.path.join(class_dir, img_name))
                    self.labels.append(self.class_to_idx.get(class_name))

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]

        if self.transform: 
            image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.image_paths)    

    def save_classes(self, obj_path=CLASSES_PATH):
        '''
        Should be used after the training instance.\\
        The number of train classes should be equal to the number of val classes after the stratified split.
        '''
        classes = tuple(self.classes)
        with open(obj_path, "wb") as f: 
            pickle.dump(obj=classes, file=f)

    @staticmethod
    def load_classes(obj_path=CLASSES_PATH):
        with open(obj_path, "rb") as f:
            obj = pickle.load(f)
        return obj


def show_random_images(data: DataLoader, n=5):
    i = 0
    for images, labels in data:
        plt.imshow(v2.ToPILImage()(images[0]))
        plt.show()
        print(f"Метка класса: {labels[0]}")
        i += 1
        if i >= n: break