import argparse
import logging
import torch
import data_setup, engine, model_builder
from config import MulticlassConfig
from torch.utils.tensorboard import SummaryWriter
from utils import save_model, EarlyStopping


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler('training.log')
    ]
)
logger = logging.getLogger()


# SEED & target device
SEED = 42 
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"


def main(args):
    print(f"[INFO] Training a model for {args.num_epochs} epochs with batch size {args.batch_size} using {args.hidden_units} hidden units and a learning rate of {args.learning_rate}")
    logger.info(f"Training a model for {args.num_epochs} epochs with batch size {args.batch_size} using {args.hidden_units} hidden units and a learning rate of {args.learning_rate}")
    logger.info(f"Training data file path: {args.train_json}")
    logger.info(f"Testing/validation data file path: {args.test_json}")

    train_dataloader, test_dataloader = data_setup.create_dataloaders(
            train_json=args.train_json,
            test_json=args.test_json,
            load_data_func=data_setup.load_data_multi,
            batch_size=args.batch_size,
            mode = args.mode)
    
    model = model_builder.MulticlassNN(input_size=88,
                                    hidden_units=args.hidden_units,
                                    output_size=3).to(device)
    
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=7)
    #early_stopping = EarlyStopping(patience=7, verbose=True, trace_func=logger.info)

    writer = SummaryWriter("runs/multiclass_classification")

    engine.train(model=model,
             train_dataloader=train_dataloader,
             test_dataloader=test_dataloader,
             loss_fn=loss_fn,
             optimizer=optimizer,
             epochs=args.num_epochs,
             writer=writer,
             #scheduler=scheduler,
             #early_stopping=early_stopping,
             mode=args.mode,
             device=device)
    
    save_model(model=model,
                 target_dir="models",
                 model_name="multiclass_mode_with_loginfo_test_version.pth")
           

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Get some hyparameters.")
    parser.add_argument("--num_epochs", type=int, default=MulticlassConfig.NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=MulticlassConfig.BATCH_SIZE)
    parser.add_argument("--hidden_units", type=int, default=MulticlassConfig.HIDDEN_UNITS)
    parser.add_argument("--learning_rate", type=float, default=MulticlassConfig.LEARNING_RATE)
    parser.add_argument("--train_json", type=str, default=MulticlassConfig.train_json)
    parser.add_argument("--test_json", type=str, default=MulticlassConfig.test_json)
    parser.add_argument("--mode", type=str, default="multiclass", choices=["binary", "multiclass"])
    

    args = parser.parse_args()
    main(args)
