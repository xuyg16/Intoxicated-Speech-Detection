import argparse
import torch
import data_setup, engine, model_builder
from config import MulticlassConfig
from torch.utils.tensorboard import SummaryWriter
from utils import save_model


# SEED & target device
SEED = 42 
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
           

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Get some hyparameters.")
    parser.add_argument("--num_epochs", type=int, default=Multiclass.NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=Multiclass.BATCH_SIZE)
    parser.add_argument("--hidden_units", type=int, default=Multiclass.HIDDEN_UNITS)
    parser.add_argument("--learning_rate", type=float, default=Multiclass.LEARNING_RATE)
    parser.add_argument("--train_json", type=str, default=Multiclass.train_json)
    parser.add_argument("--test_json", type=str, default=Multiclass.test_json)
    parser.add_argument("--mode", type=str, default="multiclass", choices=["binary", "multiclass"])
    

    args = parser.parse_args()
    print(f"[INFO] Training a model for {args.num_epochs} epochs with batch size {args.batch_size} using {args.hidden_units} hidden units and a learning rate of {args.learning_rate}")
<<<<<<< HEAD:modular/argparse_mode_multi.py
    print(f"[INFO] Training data file path: {args.train_json}")
    print(f"[INFO] Testing/validation data file path: {args.test_json}")     
    print(f"Training on: {device}")   
=======
    # print(f"[INFO] Training data file path: {args.train_json}")
    # print(f"[INFO] Testing/validation data file path: {args.test_json}")     
>>>>>>> e30476b0a048664cde0eb061d243b7be82413ea5:modular/train_multiclass_classifier.py

    train_dataloader, test_dataloader = data_setup.create_dataloaders(
        train_json=args.train_json,
        test_json=args.test_json,
        load_data_func=data_setup.load_data_multi,
        batch_size=args.batch_size,
        mode = args.mode)
    
<<<<<<< HEAD:modular/argparse_mode_multi.py
    model = model_builder.ImprovedNN_multi(input_size=88,
=======
    model = model_builder.MulticlassNN(input_size=88,
>>>>>>> e30476b0a048664cde0eb061d243b7be82413ea5:modular/train_multiclass_classifier.py
                                    hidden_units=args.hidden_units,
                                    output_size=3).to(device)


    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), 
                                lr=args.learning_rate)
    writer = SummaryWriter("runs/multiclass_classification")
    engine.train(model=model,
             train_dataloader=train_dataloader,
             test_dataloader=test_dataloader,
             loss_fn=loss_fn,
             optimizer=optimizer,
             epochs=args.num_epochs,
             writer=writer,
             mode=args.mode,
             device=device)
    
    save_model(model=model,
                 target_dir="models",
                 model_name="multiclass_model_ImprovedNN.pth")

# Import and use the function in main script.