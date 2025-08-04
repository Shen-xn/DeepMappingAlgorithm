import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D

# 1. Data Preparation
def generate_data(num_samples=1000):
    x = np.linspace(-2, 2, num_samples)
    y = np.maximum(0, x)  # Target ReLU function
    return torch.FloatTensor(x).view(-1, 1), torch.FloatTensor(y).view(-1, 1)

# 2. Neural Network Definition
class ReLUNet(nn.Module):
    def __init__(self, hidden_size=1):
        super().__init__()
        self.fc1 = nn.Linear(1, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.fc2(x)

# 3. Training Configuration
def train_model(model, x, y, epochs=2000, lr=0.01):
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    
    losses = []
    snapshots = []  # Store intermediate results
    
    for epoch in tqdm(range(epochs)):
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        # Save intermediate results every 100 epochs
        if epoch % 100 == 0 or epoch == epochs-1:
            with torch.no_grad():
                snapshots.append((epoch, model(x).numpy(), loss.item()))
    
    return losses, snapshots

# 4. Visualization Function
def visualize(x, y, losses, snapshots):
    # Create 3D figure
    fig = plt.figure(figsize=(18, 6))
    
    # 1. Loss Curve
    ax1 = fig.add_subplot(131)
    ax1.plot(losses)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss Curve')
    ax1.grid(True)
    
    # 2. Final Fitting Result
    ax2 = fig.add_subplot(132)
    ax2.plot(x.numpy(), y.numpy(), 'r-', label='Target ReLU')
    ax2.plot(x.numpy(), snapshots[-1][1], 'b--', label='Final Prediction')
    ax2.set_title('Final Fitting Result')
    ax2.legend()
    
    # 3. 3D Training Process Dynamics
    ax3 = fig.add_subplot(133, projection='3d')
    
    # Prepare 3D data
    X_3d = np.array([x.numpy() for _ in range(len(snapshots))]).squeeze()
    Y_3d = np.array([np.arange(len(snapshots)) for _ in range(len(x))]).T
    Z_3d = np.array([snap[1].squeeze() for snap in snapshots])
    
    # Plot target function plane
    xx = np.linspace(-2, 2, 100)
    yy = np.linspace(0, len(snapshots)-1, len(snapshots))
    xx, yy = np.meshgrid(xx, yy)
    zz = np.maximum(0, xx)
    
    ax3.plot_surface(xx, yy, zz, color='r', alpha=0.3, label='Target')
    surf = ax3.plot_surface(X_3d, Y_3d, Z_3d, color='b', alpha=0.8, label='Prediction')
    
    ax3.set_xlabel('Input x')
    ax3.set_ylabel('Training Epoch')
    ax3.set_zlabel('Output')
    ax3.set_title('Training Process Dynamics')
    
    plt.tight_layout()
    plt.show()

# 5. Main Program
if __name__ == "__main__":
    # Generate data
    x, y = generate_data(500)
    
    # Create model
    model = ReLUNet(hidden_size=1)
    
    # Train model
    losses, snapshots = train_model(model, x, y, epochs=300, lr=0.1)
    
    # Visualize results
    visualize(x, y, losses, snapshots)