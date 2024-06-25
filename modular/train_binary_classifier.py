import torch
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, List, Tuple
import engine
import numpy



def train(model: torch.nn.Module,
          train_dataloader: DataLoader,
          test_dataloader: DataLoader,
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module,
          epochs: int,
          device: torch.device) -> Dict[str, List]:
    """Trains and tests a Pytorch model.
    Passes a target PyTorch models throgh train_step() and test_step() functions 
    for a number of epochs, training and testing the model in the same epoch loop.

    Returns:
    A dictionary of training and testing loss as well as training and
    testing accuracy metrics. Each metric has a value in a list for 
    each epoch.
    In the form: {train_loss: [...],
                  train_acc: [...],
                  test_loss: [...],
                  test_acc: [...]} 
    For example if training for epochs=2: 
                 {train_loss: [2.0616, 1.0537],
                  train_acc: [0.3945, 0.3945],
                  test_loss: [1.2641, 1.5706],
                  test_acc: [0.3400, 0.2973]}
    """
    
    results = {"train_loss": [],
               "train_acc": [],
               "test_loss": [],
               "test_acc":[]}
    Write = SummaryWriter("runs/binary_classifier")
    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = engine.train_step(model=model,
                                           dataloader=train_dataloader,
                                           loss_fn=loss_fn,
                                           optimizer=optimizer,
                                           device=device)
        test_loss, test_acc = engine.test_step(model=model,
                                        dataloader=test_dataloader,
                                        loss_fn=loss_fn,
                                        device=device)
        #print(
            #f"Epoch: {epoch+1} | "
            #f"train_loss: {train_loss:.4f} | "
            #f"train_acc: {train_acc:.4f} | "
            #f"test_loss: {test_loss:.4f} | "
            #f"test_acc: {test_acc:.4f}"
        #)

        # Update results dictionary
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)
        
    return results