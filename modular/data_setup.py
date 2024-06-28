import json
import torch
from torch.utils.data import Dataset, DataLoader


def collate_with_padding(features):
    return torch.nn.utils.rnn.pad_sequence(features)
    

""" Contains various functions to prepare data for different models"""

def load_data_binary(targ_json):
    with open(targ_json, 'r') as f:
         data = json.load(f)
    features = []
    labels = []
    for file_name, content in data.items():
        label = 1 if content['condition'] == 'intoxicated' else 0 # Have to be careful to keep using 'condiCtion'
        labels.append(label)
        sub_features = []
        for key, value in content.get('features', {}).items():
            sub_features.extend(value)
        features.append(sub_features)

    # print("Labels before training:", set(labels))   
    #class_0 = 0
    #class_1 = 0

    #for i in labels:
    #    if i == 0:
    #        class_0 += 1
    #    elif i == 1:
    #        class_1 += 1
    #print(f"class_0: {class_0/len(labels)}")
    #print(f"class_1: {class_1/len(labels)}")
    return features, labels


def load_data_multi(targ_json):
    with open(targ_json, 'r') as f:
         data = json.load(f)
    features = []
    labels = [] 
    baks = []
    for file_name, content in data.items():
        bak = float(content['bak'])
        baks.append(bak)
        if bak < 0.0004:
            label = 0
        elif 0.0004 <= bak < 0.0009:
            label = 1
        elif 0.0009 < bak:
            label = 2
        else:
            # Handle case if bak is out of the specified range
            continue

        labels.append(label)
        sub_features = []
        
        for key, value in content.get('features', {}).items():
            sub_features.extend(value)
        features.append(sub_features)
    return features, labels


class CustomDatasetALC(Dataset):
    """ load_data is a function to determine what kinds of features and labels we want to
    put it the model, in this case, we just need drunk and sober features.
    Add a function to prepare data for multiclass classification.
    """
    def __init__(self, load_data_func, targ_json, mode):
        features_list, labels_list = load_data_func(targ_json)
        self.features = [torch.tensor(feature, dtype=torch.float32) for feature in features_list]
        self.labels = torch.tensor(labels_list, dtype=torch.float32).view(-1, 1)  # Ensure labels are (batch_size, 1)
       
        
        if mode == "binary":
            self.labels = torch.tensor(labels_list, dtype=torch.float32)
        elif mode == "multiclass":
            self.labels = torch.tensor(labels_list, dtype=torch.long)
        #self.labels = labels.clone().detach()
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
    

def create_dataloaders(
        train_json: str,
        test_json: str,
        load_data_func,
        batch_size: int,
        mode:str
        #collate_fn=collate_with_padding,
):
    """Creates training and testing(validation) DataLoaders.

    Args:
    train_json: Path to json file of training dataset.
    test_json: Path to json file of testing dataset.
    load_data_func: functions for returning different features and labels lists, used for custom Dataset.
    batch_size: Number of smaples per batch in each of the DataLoaders.
    collate_fn: padding different lengths. (Functions should be added later on in this file)
    num_workers: An integer for number of workers per DataLoader.

    Returns:
    A tuple of (train_dataloader, test_dataloader)
    """
    train_data = CustomDatasetALC(load_data_func, train_json, mode)
    test_data = CustomDatasetALC(load_data_func, test_json, mode)

    train_dataloader = DataLoader(
        train_data,
        batch_size=batch_size,
        #collate_fn=collate_with_padding,
        shuffle=True,
        pin_memory=True,
        drop_last=True
    )
    test_dataloader = DataLoader(
        test_data,
        batch_size=1,
        #collate_fn=collate_with_padding,
        shuffle=False,
        pin_memory=True,
    )
    return train_dataloader, test_dataloader

#load_data_binary("/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/student_directories/VV/intoxicated-speech-detection/dataset/Functionals_train_30_withBak.json")



