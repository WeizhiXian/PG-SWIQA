import os
import pandas as pd
import shutil
import cv2
from sklearn.model_selection import train_test_split
import numpy as np
import torch
import json
import random
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def random_augmentation():
    augmentation_transforms = [
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.RandomVerticalFlip(p=1.0),
        transforms.RandomRotation(degrees=(-15, 15))
    ]
    num_ops = random.randint(1, 2)
    selected_transforms = random.sample(augmentation_transforms, num_ops)
    return transforms.Compose(selected_transforms)


class CustomDataset(Dataset):
    def __init__(self, data_root, image_names, labels, train=False):
        self.data_root = data_root
        self.image_names = image_names
        self.labels = labels
        # self.transform = None
        self.transform = transforms.Compose([
            transforms.Resize((480, 640), antialias=False)])
        self.train = train
        self.aug = random_augmentation()

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        image_path = os.path.join(self.data_root, self.image_names[idx])
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        image = np.transpose(image, (2, 0, 1))
        image = torch.tensor(image, dtype=torch.float32) / 255.0
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        no_aug = torch.rand(1).numpy()[0]
        if no_aug > 0.5 and self.train:
            image = self.aug(image)

        if self.transform:
            image = self.transform(image)

        return {'image_path': image_path,
                'image': image,
                'label': label}


def move_files(image_names, data_path, target_dir):
    for image_name in image_names:
        source = os.path.join(data_path, image_name)
        destination = os.path.join(target_dir, image_name)
        if os.path.isfile(source):
            shutil.copy(source, destination)
        else:
            print(f"File {source} does not exist.")


def split_dataset(mos_file, data_path, test_size=0.3, random_state=42):

    df = pd.read_excel(mos_file)

    image_names = df.iloc[:, 0].values
    labels = df.iloc[:, 1].values

    train_images, test_images, train_labels, test_labels = train_test_split(
        image_names, labels, test_size=test_size, random_state=random_state)

    train_dir = os.path.join(data_path, 'train')
    test_dir = os.path.join(data_path, 'test')

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    move_files(train_images, data_path, train_dir)
    move_files(test_images, data_path, test_dir)

    print("Split Dataset Done!\n")

    train_dataset = CustomDataset(train_dir, train_images, train_labels, True)
    test_dataset = CustomDataset(test_dir, test_images, test_labels)

    return train_dataset, test_dataset


def save_dataset(train_dataset, test_dataset, data_path):

    os.makedirs(data_path, exist_ok=True)

    torch.save(train_dataset, os.path.join(data_path, 'train/train_dataset.pth'))
    torch.save(test_dataset, os.path.join(data_path, 'test/test_dataset.pth'))

    print("Save Dataset Done!\n")


def load_dataset(data_path):
    train_dataset = torch.load(os.path.join(data_path, 'train/train_dataset.pth'))
    test_dataset = torch.load(os.path.join(data_path, 'test/test_dataset.pth'))

    print("Load Dataset Done!\n")

    return train_dataset, test_dataset

