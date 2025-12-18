import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm

from src.config import output_directory

FEATURE_DIR = os.path.join(
    output_directory.replace('processed_data', ''), 'features'
)
os.makedirs(FEATURE_DIR, exist_ok=True)

# PREPROCESSING (NO AUGMENTATION FOR FROZEN CNN)\

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_resnet_feature_extractor(device):
    print("Loading ResNet18...")
    model = models.resnet18(pretrained=True)
    model = nn.Sequential(*list(model.children())[:-1])
    model.to(device)
    model.eval()
    print("Model loaded!\n")
    return model


def extract_single_feature(img_path, model, transform, device):
    try:
        img = Image.open(img_path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            features = model(img_tensor)

        return features.squeeze().cpu().numpy()

    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return None


def extract_features_for_split(data_dir, split, model, device):
    split_path = os.path.join(data_dir, split)
    species_list = sorted(
        d for d in os.listdir(split_path)
        if os.path.isdir(os.path.join(split_path, d))
    )

    print(f"Processing {split} data...")

    all_features, all_labels = [], []

    for species_idx, species in enumerate(species_list):
        species_path = os.path.join(split_path, species)
        images = [
            f for f in os.listdir(species_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        for img_file in tqdm(images, desc=f"  {species}", leave=False):
            img_path = os.path.join(species_path, img_file)
            features = extract_single_feature(
                img_path, model, preprocess, device
            )

            if features is not None:
                all_features.append(features)
                all_labels.append(species_idx)

    return np.array(all_features), np.array(all_labels), species_list


def save_features(features, labels, species_names, split):
    np.save(os.path.join(FEATURE_DIR, f"{split}_features.npy"), features)
    np.save(os.path.join(FEATURE_DIR, f"{split}_labels.npy"), labels)

    species_file = os.path.join(FEATURE_DIR, "species_names.txt")
    if not os.path.exists(species_file):
        with open(species_file, "w") as f:
            for s in species_names:
                f.write(f"{s}\n")


def extract_all_features(data_dir):
    print("=" * 60)
    print("FEATURE EXTRACTION (FROZEN CNN – NO AUGMENTATION)")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_resnet_feature_extractor(device)

    for split in ["train", "val", "test"]:
        features, labels, species = extract_features_for_split(
            data_dir, split, model, device
        )
        save_features(features, labels, species, split)

    print("=" * 60)
    print("COMPLETE!")
    print(f"Features saved in: {FEATURE_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    from src.config import output_directory as PROC_DATA_DIR
    extract_all_features(PROC_DATA_DIR)
