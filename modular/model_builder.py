import torch
from torch import nn

# drop out, batchnorm

class SimpleNN(nn.Module):
    def __init__(self, input_size, hidden_units, output_size):
        super().__init__()
        self.binary_classify = nn.Sequential(
            #nn.Dropout(p=0.2, inplace=True),
            nn.Linear(input_size, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, output_size),
            nn.Sigmoid()
        )
        print(f"instantiate the model with {sum(p.numel() for p in self.parameters() if p.requires_grad)} params")
    def forward(self, input_size):
        return self.binary_classify(input_size)
    
class MulticlassNN(nn.Module):
    def __init__(self, input_size, hidden_units, output_size):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, hidden_units),
            nn.BatchNorm1d(hidden_units),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(hidden_units, hidden_units * 2),
            nn.BatchNorm1d(hidden_units * 2),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(hidden_units * 2, hidden_units),
            nn.BatchNorm1d(hidden_units),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(hidden_units, output_size)
        )
        print(f"instantiate the model with {sum(p.numel() for p in self.parameters() if p.requires_grad)} params")
    
    def forward(self, x):
        out = self.fc(x)
        return out



class ImprovedNN(nn.Module):
    def __init__(self, input_size, hidden_units, output_size):
        super(ImprovedNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_units)
        self.bn1 = nn.BatchNorm1d(hidden_units)
        self.tanh1 = nn.Tanh() # Tanh is for deeper nns
        self.dropout1 = nn.Dropout(p=0.3)  
        
        self.fc2 = nn.Linear(hidden_units, hidden_units)
        self.bn2 = nn.BatchNorm1d(hidden_units)
        self.tanh2 = nn.Tanh()
        self.dropout2 = nn.Dropout(p=0.3)  
        
        self.fc3 = nn.Linear(hidden_units, hidden_units)
        self.bn3 = nn.BatchNorm1d(hidden_units)
        self.tanh3 = nn.Tanh()
        self.dropout3 = nn.Dropout(p=0.3) 
        
        self.fc4 = nn.Linear(hidden_units, output_size)
        self.sigmoid = nn.Sigmoid()
        print(f"instantiate the model with {sum(p.numel() for p in self.parameters() if p.requires_grad)} params")

    def forward(self, x):
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.tanh1(out)
        out = self.dropout1(out)
        
        out = self.fc2(out)
        out = self.bn2(out)
        out = self.tanh2(out)
        out = self.dropout2(out)
        
        out = self.fc3(out)
        out = self.bn3(out)
        out = self.tanh3(out)
        out = self.dropout3(out)
        
        out = self.fc4(out)
        out = self.sigmoid(out)
        return out
