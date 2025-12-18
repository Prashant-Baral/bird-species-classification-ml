import os
import shutil
import random
from typing import List, Dict, Tuple
from src.config import  source_directory,output_directory,SEED,Num_species,Images_per_species,Train_ratio,Val_ratio

from src.data_utils import filter_invalid_species,select_random_species,split_list

random.seed(SEED)


def prepare_dataset(source_dir: str,
                   output_dir: str,
                   num_species: int,
                   images_per_species: int,
                   train_ratio: float,
                   val_ratio: float,
                   seed: int) -> Tuple[List[str], Dict[str, int]]:



    print("Preparing dataset...")


    #filter valid species
    print(f"\n1. Filtering species who has images more than 30")
    valid = filter_invalid_species(source_dir,images_per_species)
    print("Number of valid species: ", len(valid))


    #randomly selecting the species
    print(f"\n2. Selecting species ")
    selected = select_random_species(valid,num_species,seed)
    print("Number of selected species: ", len(selected))
    for species in selected:
        print(f"\t{species}\n")

    #Creating directories
    print("\n3. Creating directories")
    for split in ['train', 'val', 'test']:
        for species in selected:
            path = os.path.join(output_dir, split, species)
            os.makedirs(path, exist_ok=True)
    print("Directories created")

    #splitting and copying the images to the each directory
    print("\n4. Splitting and copying images")
    stats = {'train': 0, 'val': 0, 'test': 0}
    for species in selected:
        species_path = os.path.join(source_dir, species)

        # Get the images from the source
        all_images = [f for f in os.listdir(species_path)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        # Sample if needed
        if len(all_images) > images_per_species:
            all_images = random.sample(all_images, images_per_species)

        # Split the images
        splits = split_list(all_images, train_ratio, val_ratio)

        # Copy files
        for split_name, images in splits.items():
            dest = os.path.join(output_dir, split_name, species)

            for img in images:
                src = os.path.join(species_path, img)
                dst = os.path.join(dest, img)
                shutil.copy2(src, dst)

            stats[split_name] += len(images)

        # Summary
    print("\n5. Summary:")
    print(f"   Train: {stats['train']} images")
    print(f"   Val:   {stats['val']} images")
    print(f"   Test:  {stats['test']} images")
    print(f"   Total: {sum(stats.values())} images")
    print("\n Completed the data preparation")

    return selected, stats


if __name__ == "__main__":
    species, stats = prepare_dataset(
        source_dir=source_directory,
        output_dir=output_directory,
        num_species=Num_species,
        images_per_species=Images_per_species,
        train_ratio=Train_ratio,
        val_ratio=Val_ratio,
        seed=SEED
    )