import os
import shutil
import random
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path

# 获取基础路径（脚本所在目录的父目录）
BASE_PATH = Path(__file__).parent.parent

# 定义相对路径
Dataset_Path = BASE_PATH / 'fc_matrices'
target_data_path = BASE_PATH / 'processed_data' / 'ABIDE_CC200_FC'
phenotypic_file = BASE_PATH / 'processed_data' / 'Phenotypic_V1_0b_preprocessed1.csv'

# Configuration
class Config:
    # Get the base path (where the script is located)
    BASE_PATH = BASE_PATH
    
    # Define relative paths
    DATASET_PATH = Dataset_Path
    TARGET_DATA_PATH = target_data_path
    PHENOTYPIC_FILE = phenotypic_file
    
    # Dataset split configuration
    VAL_FRACTION = 0.2
    RANDOM_SEED = 42
    
    # Class imbalance threshold
    IMBALANCE_THRESHOLD = 0.1

def create_directories(target_path):
    """Create directories for train and validation sets."""
    (target_path / 'train').mkdir(parents=True, exist_ok=True)
    (target_path / 'val').mkdir(parents=True, exist_ok=True)

def load_and_categorize_files(dataset_path, phenotypic_data):
    """Categorize files based on diagnostic group."""
    asd_files = []
    non_asd_files = []
    
    for img_file in os.listdir(dataset_path):
        pattern_match = img_file.split('_rois_cc200_fc.npy')[0]
        file_id_match = phenotypic_data[phenotypic_data['FILE_ID'] == pattern_match]
        
        if not file_id_match.empty:
            dx_group = file_id_match['DX_GROUP'].values[0]
            if dx_group == 1:  # ASD
                asd_files.append(img_file)
            elif dx_group == 2:  # Control
                non_asd_files.append(img_file)
    
    return asd_files, non_asd_files

def split_dataset(asd_files, non_asd_files, val_frac):
    """Split dataset into training and validation sets."""
    val_asd_size = int(len(asd_files) * val_frac)
    val_non_asd_size = int(len(non_asd_files) * val_frac)
    
    val_asd_files = asd_files[:val_asd_size]
    train_asd_files = asd_files[val_asd_size:]
    val_non_asd_files = non_asd_files[:val_non_asd_size]
    train_non_asd_files = non_asd_files[val_non_asd_size:]
    
    train_files = train_asd_files + train_non_asd_files
    val_files = val_asd_files + val_non_asd_files
    
    random.shuffle(train_files)
    random.shuffle(val_files)
    
    return (train_files, val_files, 
            train_asd_files, train_non_asd_files,
            val_asd_files, val_non_asd_files)

def print_statistics(img_paths, asd_files, non_asd_files, train_files, val_files,
                    train_asd_files, train_non_asd_files, val_asd_files, val_non_asd_files):
    """Print dataset statistics."""
    print('Total files:', len(img_paths))
    print('ASD files:', len(asd_files))
    print('Control files:', len(non_asd_files))
    
    print('\nTraining set:')
    print('Total training files:', len(train_files))
    print('ASD training files:', len(train_asd_files))
    print('Control training files:', len(train_non_asd_files))
    print('ASD to Control ratio in training:', 
          len(train_asd_files) / len(train_non_asd_files) if len(train_non_asd_files) > 0 else "N/A")
    
    print('\nValidation set:')
    print('Total validation files:', len(val_files))
    print('ASD validation files:', len(val_asd_files))
    print('Control validation files:', len(val_non_asd_files))
    print('ASD to Control ratio in validation:', 
          len(val_asd_files) / len(val_non_asd_files) if len(val_non_asd_files) > 0 else "N/A")

def copy_files(files, src_path, dst_path, desc):
    """Copy files from source to destination with progress bar."""
    for file in tqdm(files, desc=desc):
        shutil.copy(src_path / file, dst_path / file)

def check_class_balance(train_files, train_asd_files, train_non_asd_files, threshold):
    """Check and report class balance information."""
    asd_train_ratio = len(train_asd_files) / len(train_files) if train_files else 0
    non_asd_train_ratio = len(train_non_asd_files) / len(train_files) if train_files else 0
    
    print("\nClass distribution in training set:")
    print(f"ASD: {asd_train_ratio:.2%}")
    print(f"Control: {non_asd_train_ratio:.2%}")
    
    if abs(asd_train_ratio - 0.5) > threshold:
        print("\nNote: There is a class imbalance in the training set.")
        print("Consider using class weights during training to address this:")
        
        total_samples = len(train_files)
        class_weights = {
            0: total_samples / (2 * len(train_asd_files)) if len(train_asd_files) > 0 else 1.0,
            1: total_samples / (2 * len(train_non_asd_files)) if len(train_non_asd_files) > 0 else 1.0
        }
        
        print(f"Class weights: {class_weights}")
        print("Use these weights in your loss function or data sampler to balance the training.")

def main():
    """Main function to execute the dataset division process."""
    # Set random seed for reproducibility
    random.seed(Config.RANDOM_SEED)
    
    # Create necessary directories
    create_directories(Config.TARGET_DATA_PATH)
    
    # Load phenotypic data
    phenotypic_data = pd.read_csv(Config.PHENOTYPIC_FILE)
    
    # Get all image files
    img_paths = os.listdir(Config.DATASET_PATH)
    
    # Categorize files
    asd_files, non_asd_files = load_and_categorize_files(Config.DATASET_PATH, phenotypic_data)
    
    # Shuffle files
    random.shuffle(asd_files)
    random.shuffle(non_asd_files)
    
    # Split dataset
    (train_files, val_files, 
     train_asd_files, train_non_asd_files,
     val_asd_files, val_non_asd_files) = split_dataset(asd_files, non_asd_files, Config.VAL_FRACTION)
    
    # Print statistics
    print_statistics(img_paths, asd_files, non_asd_files, train_files, val_files,
                    train_asd_files, train_non_asd_files, val_asd_files, val_non_asd_files)
    
    # Copy files
    copy_files(train_files, Config.DATASET_PATH, Config.TARGET_DATA_PATH / 'train', "Copying training files")
    copy_files(val_files, Config.DATASET_PATH, Config.TARGET_DATA_PATH / 'val', "Copying validation files")
    
    # Check class balance
    check_class_balance(train_files, train_asd_files, train_non_asd_files, Config.IMBALANCE_THRESHOLD)

if __name__ == "__main__":
    main()


