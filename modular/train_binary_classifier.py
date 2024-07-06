import argparse
import torch
import data_setup, engine, model_builder
from config import BinaryConfig
from torch.utils.tensorboard import SummaryWriter
from utils import save_model
from skorch import NeuralNetBinaryClassifier
from sklearn.model_selection import GridSearchCV
import numpy as np
from torch import nn

torch.cuda.empty_cache() # 30.6.

# SEED & target device
SEED = 42 
torch.manual_seed(SEED)
device = "cuda:0" if torch.cuda.is_available() else "cpu"

# Addition 28.6.
#def dataloader_to_numpy(dataloader):
#    X_list, y_list = [], []
#    for X, y in dataloader:
#        X_list.append(X.numpy())
#        y_list.append(y.numpy().astype(np.int64))
#s    return np.concatenate(X_list), np.concatenate(y_list)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Get some hyperparameters.")
    parser.add_argument("--num_epochs", type=int, default=BinaryConfig.NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BinaryConfig.BATCH_SIZE)
    parser.add_argument("--hidden_units", type=int, default=BinaryConfig.HIDDEN_UNITS)
    parser.add_argument("--learning_rate", type=float, default=BinaryConfig.LEARNING_RATE)
    parser.add_argument("--train_json", type=str, default=BinaryConfig.train_json)
    parser.add_argument("--test_json", type=str, default=BinaryConfig.test_json)
    parser.add_argument("--mode", type=str, default="binary", choices=["binary", "multiclass"])
    

    args = parser.parse_args()
    print(f"[INFO] Training a model for {args.num_epochs} epochs with batch size {args.batch_size} using {args.hidden_units} hidden units and a learning rate of {args.learning_rate}")
    print(f"[INFO] Training data file path: {args.train_json}")
    print(f"[INFO] Testing/validation data file path: {args.test_json}")
    print(f"Training on: {device}")     

    train_dataloader, test_dataloader = data_setup.create_dataloaders(
        train_json=args.train_json,
        test_json=args.test_json,
        load_data_func=data_setup.load_data_binary,
        batch_size=args.batch_size,
        mode=args.mode)
    
    # Debug print to ensure dataloader is created
    print(f"[INFO] train_dataloader: {train_dataloader}")
    print(f"[INFO] Number of batches in train_dataloader: {len(train_dataloader)}")

    """
    # Convert DataLoader to numpy arrays
    X, y = dataloader_to_numpy(train_dataloader)
    # Ensure y contains only 0 and 1
    y = torch.clamp(torch.tensor(y), min=0, max=1).numpy()
    # Debug print to ensure X and y are created correctly
    print(f"[INFO] X shape: {X.shape}, y shape: {y.shape}, y unique values: {np.unique(y)}")

    
    ImprovedNN_binary_model = NeuralNetBinaryClassifier(
        module=model_builder.ImprovedNN_binary,
        module__input_size=88,
        module__hidden_units=args.hidden_units,
        module__output_size=1,  # For binary classification
        max_epochs=args.num_epochs,
        lr=args.learning_rate,
        batch_size=args.batch_size,
        criterion=nn.BCEWithLogitsLoss,
        optimizer=torch.optim.Adam,  
        device=device  
        )

    print(ImprovedNN_binary_model.initialize())

    # Define the grid search parameters     
    param_grid = {
        #'batch_size': [10], # best batch_size = 10
        #'max_epochs': [20, 40], # best epoch = 40
        'lr': [0.0001, 0.001]  
    }

    # Apply GridSearc   hCV
    grid = GridSearchCV(estimator=ImprovedNN_binary_model, param_grid=param_grid, n_jobs=-1, cv=3)

    # Ensure y is in the correct shape and type
    y = y.astype(np.float32)
    grid_result = grid.fit(X, y)

    # Summarize results
    print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
    means = grid_result.cv_results_['mean_test_score']
    stds = grid_result.cv_results_['std_test_score']
    params = grid_result.cv_results_['params']
    for mean, stdev, param in zip(means, stds, params):
        print("%f (%f) with: %r" % (mean, stdev, param))

    model = grid_result.best_estimator_.module_
"""

    model = model_builder.ImprovedNN_binary(input_size=88,
                                    hidden_units=args.hidden_units,
                                    output_size=1).to(device)

    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate) # best with: optim.Adam
    writer = SummaryWriter("runs/binary_classification")
    engine.train(
        model=model,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        epochs=args.num_epochs,
        writer=writer,
        mode=args.mode,
        device=device
    )

    save_model(
        model=model,
        target_dir="models",
        model_name="binary_model_ImprovedNN.pth"
    )
