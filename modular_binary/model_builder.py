import torch
from torch import nn

class SimpleNN(nn.Module):
    def __init__(self, input_size, hidden_units, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_units) # fc stands for fully connected, each neuron is connected to every neuron in the previous layer.
        self.relu = nn.ReLU() # Activation func: Applies a non-linear transformation to the output of fc1
        self.fc12 = nn.Linear(hidden_units, hidden_units) # fc stands for fully connected, each neuron is connected to every neuron in the previous layer.
        self.fc2 = nn.Linear(hidden_units, output_size)
        self.sigmoid = nn.Sigmoid() # sigmoid because it outputs a value between 0-1, good for binary classification
        #print(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def forward(self, input_size): # in_features = matches inner dimension of input 
        out = self.fc1(input_size)
        out = self.relu(out)
        out = self.fc12(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        return out
    
class ImprovedNN(nn.Module):
    def __init__(self, input_size, hidden_units, output_size):
        super(ImprovedNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_units)
        self.bn1 = nn.BatchNorm1d(hidden_units)
        self.relu1 = nn.Tanh() # ReLU is for deeper nns
        self.dropout1 = nn.Dropout(p=0.3)  
        
        self.fc2 = nn.Linear(hidden_units, hidden_units)
        self.bn2 = nn.BatchNorm1d(hidden_units)
        self.relu2 = nn.Tanh()
        self.dropout2 = nn.Dropout(p=0.3)  
        
        self.fc3 = nn.Linear(hidden_units, hidden_units)
        self.bn3 = nn.BatchNorm1d(hidden_units)
        self.relu3 = nn.Tanh()
        self.dropout3 = nn.Dropout(p=0.3) 
        
        self.fc4 = nn.Linear(hidden_units, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)
        
        out = self.fc2(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.dropout2(out)
        
        out = self.fc3(out)
        out = self.bn3(out)
        out = self.relu3(out)
        out = self.dropout3(out)
        
        out = self.fc4(out)
        out = self.sigmoid(out)
        return out