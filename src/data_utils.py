import os
import random
from typing import List,Dict


def filter_invalid_species(source_directory:str,min_images :int) -> List[str]:
    all_folders = os.listdir(source_directory)
    valid_species = []
    for folder in all_folders:
        folder_path = os.path.join(source_directory,folder)
        if not os.path.isdir(folder_path):
            continue
        images =[f for f in os.listdir(folder_path)
                 if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        if len(images) >= min_images:
            valid_species.append(folder)

    return sorted(valid_species)

def select_random_species(species_list:List[str],n:int,seed:int=42) -> List[int]:
    random.seed(seed)
    if n>len(species_list):
        raise ValueError(f"Cannot select {n} from {len(species_list)} species")
    return random.sample(species_list,n)

def split_list(items:List ,train_ratio:float,val_ratio:float)->Dict[str,List]:
    items_copy=items.copy()
    random.shuffle(items_copy)

    n = len(items_copy)
    train_num = int(n*train_ratio)
    val_num =  int(n*val_ratio)

    return {
        "train":items_copy[:train_num],
        "val":items_copy[train_num:train_num+val_num],
        "test":items_copy[train_num+val_num:]
    }


