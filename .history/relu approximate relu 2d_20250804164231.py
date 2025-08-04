import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
from tqdm import tqdm

# ==================== 1. Data Generation ====================
def generate_data(grid_size=20):
    """Generate 2D grid data with target function as an oblique ReLU plane"""
    x1 = np.linspace(-2, 2, grid_size)
    x2 = np.linspace(-2, 2, grid_size)
    X1, X2 = np.meshgrid(x1, x2)
    
    # Define target ReLU plane: f(x1,x2) = max(0, 1.0*x1 + 0.5*x2 - 0.3)
    Y = np.maximum(0, 1.0*X1 + 0.5*X2 - 0.3)
    
    # Convert to PyTorch tensors
    X = np.column_stack([X1.ravel(), X2.ravel()])
    X_tensor = torch.FloatTensor(X)
    Y_tensor = torch.FloatTensor(Y.reshape(-1, 1))
    
    return X_tensor, Y_tensor, (X1, X2, Y)

# ==================== 2. Network Architecture ====================
class ReLU2DNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Single hidden layer structure: 2 inputs → 1 ReLU unit → 1 output
        self.fc1 = nn.Linear(2, 1)  # Learn decision boundary
        self.fc2 = nn.Linear(1, 1)  # Adjust output scale
        self.init_weights()
        
    def init_weights(self):
        """Xavier initialization"""
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.ones_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# ==================== 3. Training Process ====================
def train_model(model, X, Y, epochs=2000, lr=0.1):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    # Training records
    losses = []
    param_history = {
        'w1': [], 'w2': [], 'b1': [],
        'w_out': [], 'b_out': []
    }
    snapshots = []
    
    progress = tqdm(range(epochs))
    for epoch in progress:
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, Y)
        loss.backward()
        optimizer.step()
        
        # Record training status
        losses.append(loss.item())
        
        # Record parameters (convert to Python scalars)
        with torch.no_grad():
            param_history['w1'].append(model.fc1.weight[0,0].item())
            param_history['w2'].append(model.fc1.weight[0,1].item())
            param_history['b1'].append(model.fc1.bias[0].item())
            param_history['w_out'].append(model.fc2.weight[0,0].item())
            param_history['b_out'].append(model.fc2.bias[0].item())
        
        # Save prediction results every 100 epochs
        if epoch % 100 == 0 or epoch == epochs-1:
            with torch.no_grad():
                snapshots.append((epoch, model(X).numpy().reshape(X1.shape)))
        
        progress.set_description(f"Loss: {loss.item():.4f}")
    
    return losses, param_history, snapshots

# ==================== 4. Visualization System ====================
def visualize(X1, X2, Y_true, losses, param_history, snapshots):
    fig = plt.figure(figsize=(18, 10))
    
    # 1. Loss curve
    ax1 = fig.add_subplot(231)
    ax1.plot(losses)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE Loss')
    ax1.set_title('Training Loss Curve')
    ax1.grid(True)
    
    # 2. Parameter change trajectory
    ax2 = fig.add_subplot(232)
    ax2.plot(param_history['w1'], label='w1 (x1 weight)')
    ax2.plot(param_history['w2'], label='w2 (x2 weight)')
    ax2.plot(param_history['b1'], label='bias')
    ax2.axhline(y=1.0, color='r', linestyle='--', alpha=0.3)
    ax2.axhline(y=0.5, color='g', linestyle='--', alpha=0.3)
    ax2.axhline(y=-0.3, color='b', linestyle='--', alpha=0.3)
    ax2.set_title('Parameter Convergence')
    ax2.legend()
    
    # 3. Final fitting result
    ax3 = fig.add_subplot(233, projection='3d')
    ax3.plot_surface(X1, X2, Y_true, alpha=0.3, color='r', label='Target')
    ax3.plot_surface(X1, X2, snapshots[-1][1], alpha=0.7, color='b', label='Prediction')
    ax3.set_title('Final Fitting Result')
    
    # 4. Decision boundary evolution
    ax4 = fig.add_subplot(234)
    for i, (epoch, pred) in enumerate(snapshots[::3]):
        ax4.contour(X1, X2, pred, levels=[0], colors=[plt.cm.viridis(i/len(snapshots[::3]))])
    ax4.set_title('Decision Boundary Evolution')
    
    # 5. Dynamic training process
    ax5 = fig.add_subplot(235, projection='3d')
    def update(i):
        ax5.clear()
        epoch, pred = snapshots[i]
        ax5.plot_surface(X1, X2, Y_true, alpha=0.2, color='r')
        ax5.plot_surface(X1, X2, pred, alpha=0.7, color='b')
        ax5.set_title(f'Epoch {epoch}')
    
    # 6. Error distribution
    ax6 = fig.add_subplot(236)
    final_error = np.abs(Y_true - snapshots[-1][1])
    contour = ax6.contourf(X1, X2, final_error, levels=20, cmap='hot')
    plt.colorbar(contour)
    ax6.set_title('Final Error Distribution')
    
    plt.tight_layout()
    plt.show()

# ==================== Main Program ====================
if __name__ == "__main__":
    # Configuration parameters
    grid_size = 20
    epochs = 2000
    lr = 0.1
    
    # Generate data
    X, Y, (X1, X2, Y_true) = generate_data(grid_size)
    
    # Create model
    model = ReLU2DNet()
    print("Initial parameters:")
    for name, param in model.named_parameters():
        print(f"{name}: {param.data}")
    
    # Train model
    losses, param_history, snapshots = train_model(model, X, Y, epochs, lr)
    
    # Visualize results
    visualize(X1, X2, Y_true, losses, param_history, snapshots)
    
    # Save final parameters
    print("\nFinal parameters:")
    for name, param in model.named_parameters():
        print(f"{name}: {param.data}")