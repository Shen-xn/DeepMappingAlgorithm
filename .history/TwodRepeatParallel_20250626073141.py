import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import numpy as np
import random
import pandas as pd
import Model.Normal_Net as NN
import time
import os
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = ""

# # 设置中文字体
# plt.rcParams['font.sans-serif'] = ['SimHei']
# plt.rcParams['axes.unicode_minus'] = False


# 设置种子
seed = 42
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# 设置全局字体大小参数
    plt.rcParams.update({
        'font.size': 16,          # 全局字体大小
        'axes.titlesize': 20,     # 标题字体大小
        'axes.labelsize': 16,     # 坐标轴标签大小
        'xtick.labelsize': 16,    # X轴刻度大小
        'ytick.labelsize': 16,    # Y轴刻度大小
        'legend.fontsize': 16     # 图例字体大小
    })

# print(f"CUDA is available: {torch.cuda.is_available()}")


complexity = 3
seed = 42


def shuffle_data(examples):
    indices = torch.randperm(examples[0].size(0))
    shuffled_data = examples[0][indices]
    shuffled_labels = examples[1][indices]
    return shuffled_data, shuffled_labels



def targetfunc_2d(x, y):
    torch.manual_seed(seed)
    # 生成随机系数张量
    random_tensor_1 = 2 * torch.rand(complexity, complexity) - 1
    random_tensor_2 = 2 * torch.rand(complexity, complexity) - 1
    random_tensor_3 = 2 * torch.rand(complexity, complexity) - 1

    z = 0

    for i in range(complexity):
        for j in range(complexity):
            z += (random_tensor_1[i,j] * torch.sin(i * torch.pi * x) * torch.sin(j * torch.pi * y) +
                  random_tensor_2[i,j] * torch.cos(i * torch.pi * x) * torch.cos(j * torch.pi * y) +
                  random_tensor_3[i,j] * torch.sin(i * torch.pi * x) * torch.cos(j * torch.pi * y))
    # z = torch.square(x) + torch.square(y)
    # z = torch.sin(torch.pi*x) + torch.cos(torch.pi*y)
    return z

# 生成训练数据
num_train = 10000
x_train = 2 * torch.rand(num_train, 2) - 1  # 二维坐标
y_train = targetfunc_2d(x_train[:,0], x_train[:,1]).reshape(-1,1)
train_set_2D = (x_train, y_train)

# 生成验证数据
num_val = 2000
x_val = 2 * torch.rand(num_val, 2) - 1
y_val = targetfunc_2d(x_val[:,0], x_val[:,1]).reshape(-1,1)
val_set_2D = (x_val, y_val)

# 生成网格测试数据
grid_size = 100
x = torch.linspace(-1, 1, grid_size)
y = torch.linspace(-1, 1, grid_size)
x_grid, y_grid = torch.meshgrid(x, y, indexing='xy')  # 生成网格坐标
z_grid = targetfunc_2d(x_grid, y_grid)


# 整合为与 train_set/val_set 相同的格式
x_grid_flat = x_grid.reshape(-1, 1)  # 形状 (grid_size*grid_size, 1)
y_grid_flat = y_grid.reshape(-1, 1)  # 形状 (grid_size*grid_size, 1)
grid_points = torch.cat([x_grid_flat, y_grid_flat], dim=1)  # 合并为 (N,2)
z_grid_flat = z_grid.reshape(-1, 1)
grid_set = (grid_points, z_grid_flat)


# # 可视化
# fig = plt.figure(figsize=(12, 6))
# ax = fig.add_subplot(111, projection='3d')
# ax.plot_surface(x_grid.numpy(), y_grid.numpy(), z_grid.numpy(), 
#                 cmap='viridis', edgecolor='none')
# ax.set_title("2D Target Function")
# ax.set_xlabel("x")
# ax.set_ylabel("y")
# ax.set_zlabel("z")
# plt.show()

# 打乱训练数据
train_set_2D = shuffle_data(train_set_2D)


class ActivationBoundaryVisualizerUniversal:
    def __init__(self, model, examples, xlim=(-2, 2), ylim=(-2, 2), save_dir="Animation_frames", overlay_mode=False, fig_size=(14, 12), dpi=150):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        self.model = model
        self.examples = examples
        self.xlim = xlim
        self.ylim = ylim
        self.overlay_mode = overlay_mode  # 新增：叠加模式开关
        self.fig_size = fig_size  # 增大图像尺寸
        self.dpi = dpi  # 新增：图像分辨率
        
        # 自动检测网络层数
        self.num_layers = model.num_layers
        
        # 调整子图布局边距
        plt.rcParams.update({'figure.subplot.wspace': 0.5})

        # 设置全局字体参数
        self._set_global_font(20, None)
        
        # 创建子图布局（根据模式调整）
        if overlay_mode:
            # 叠加模式：使用单个子图
            self.fig, self.ax = plt.subplots(1, 1, figsize=fig_size)
            self.axs = [self.ax]  # 确保为列表形式
        else:
            # 原始模式：多个子图，增大宽度比例
            self.fig, self.axs = plt.subplots(1, self.num_layers, 
                                            figsize=(fig_size[0] * self.num_layers, fig_size[1] * 1.2),
                                            gridspec_kw={'wspace': 0.5})
            if self.num_layers == 1:
                self.axs = [self.axs]
                
        self.frame_count = 0
        self._clear_previous_frames()
        self.colors = plt.cm.rainbow(np.linspace(0, 1, self.num_layers))  # 为各层分配颜色

    def _clear_previous_frames(self):
        """清除历史帧"""
        for f in os.listdir(self.save_dir):
            if f.endswith(".png"):
                os.remove(os.path.join(self.save_dir, f))
        self.frame_count = 0

    def _set_global_font(self, font_size, font_family):
        """设置matplotlib全局字体参数"""
        # 设置基本字体大小
        plt.rcParams.update({'font.size': font_size})
        
        # 如果指定了字体族，则设置字体族
        if font_family:
            plt.rcParams.update({'font.family': font_family})
        
        # 设置标题、标签等的字体大小相对基本大小的比例
        plt.rcParams.update({
            'axes.titlesize': font_size,      # 轴标题
            'figure.titlesize': font_size,    # 总标题
            'axes.labelsize': font_size,            # 轴标签
            'xtick.labelsize': font_size,     # x轴刻度标签
            'ytick.labelsize': font_size,     # y轴刻度标签
            'legend.fontsize': font_size      # 图例字体
        })

    def _get_layer_activations(self, grid_points):
        """获取各层激活值"""
        activations = []
        x = grid_points
        
        # 启用canning模式以记录历史
        self.model.canning = True
        
        # 前向传播
        _ = self.model(x)
        
        # 从模型历史中获取各层激活值
        for i in range(self.num_layers):
            if hasattr(self.model, 'activation') and self.model.activation == "PaReLU":
                # 对于PaReLU，使用hidden_output而不是hidden_input
                activations.append(self.model.history[f"hidden_output_{i}"])
            else:
                activations.append(self.model.history[f"hidden_input_{i}"])
        
        self.model.canning = False
        return activations
        
    def _plot_input_layer(self, ax, layer_idx, weights, biases):
        """可视化输入层决策边界"""
        ax.clear()
        ax.set_xlim(self.xlim)
        ax.set_ylim(self.ylim)
        # 增大标题字体并调整间距
        ax.set_title(f'Layer {layer_idx+1} Boundaries (Input Space)', pad=25) 
        ax.scatter(self.examples[0][:200,0], self.examples[0][:200,1], 
                  c='gray', alpha=0.2, s=5)
        
        total_neurons = weights.shape[0]
        
        for i in range(total_neurons):
            w1 = weights[i, 0].item()
            w2 = weights[i, 1].item()
            b = biases[i].item()
            color = plt.cm.hsv(i/total_neurons)
            
            # 计算与边界的交点
            intersections = []
            
            # 左边界 (x = x_min)
            y = (-w1 * self.xlim[0] - b) / w2
            if self.ylim[0] <= y <= self.ylim[1]:
                intersections.append((self.xlim[0], y))
                
            # 右边界 (x = x_max)
            y = (-w1 * self.xlim[1] - b) / w2
            if self.ylim[0] <= y <= self.ylim[1]:
                intersections.append((self.xlim[1], y))
                
            # 下边界 (y = y_min)
            x = (-w2 * self.ylim[0] - b) / w1
            if self.xlim[0] <= x <= self.xlim[1]:
                intersections.append((x, self.ylim[0]))
                
            # 上边界 (y = y_max)
            x = (-w2 * self.ylim[1] - b) / w1
            if self.xlim[0] <= x <= self.xlim[1]:
                intersections.append((x, self.ylim[1]))
            
            # 绘制线段（需要至少两个点）
            if len(intersections) >= 2:
                x_points = [p[0] for p in intersections[:2]]
                y_points = [p[1] for p in intersections[:2]]
                
                ax.plot(x_points, y_points, 
                       color=color, alpha=0.8, linewidth=1.5, linestyle='--')
                
                # 计算标签和箭头位置
                mid_x = np.mean(x_points)
                mid_y = np.mean(y_points)
    
                
                # 添加方向箭头
                dx = w1  # 法向量方向
                dy = w2
                length = np.hypot(dx, dy)
                if length > 0:
                    arrow_length = (self.xlim[1] - self.xlim[0]) * 0.1  # 增大箭头
                    dx = dx / length * arrow_length
                    dy = dy / length * arrow_length
                    ax.arrow(mid_x, mid_y, dx, dy, 
                            head_width=0.1, head_length=0.15,  # 增大箭头尺寸
                            fc=color, ec=color, alpha=0.8)

    def _plot_hidden_layer(self, ax, layer_idx, activations):
        """可视化隐藏层激活边界"""
        ax.clear()
        ax.set_xlim(self.xlim)
        ax.set_ylim(self.ylim)
        # 增大标题字体并调整间距
        ax.set_title(f'Layer {layer_idx+1} Activation Boundaries', pad=25) 
        
        # 绘制训练数据点
        ax.scatter(self.examples[0][:200,0], self.examples[0][:200,1],
                  c='gray', alpha=0.2, s=8)  # 增大点尺寸
        
        # 绘制每个神经元的决策边界
        grid_size = 400
        xx = torch.linspace(*self.xlim, grid_size)
        yy = torch.linspace(*self.ylim, grid_size)
        xx, yy = torch.meshgrid(xx, yy, indexing='ij')  # 显式指定索引
        
        num_neurons = activations.shape[1]
        z = activations.reshape(grid_size, grid_size, num_neurons).numpy()
        
        for neuron_idx in range(num_neurons):
            color = plt.cm.hsv(neuron_idx/num_neurons)
            
            # 绘制等高线，加粗线条
            cs = ax.contour(xx.numpy(), yy.numpy(), z[:,:,neuron_idx], 
                           levels=[0], colors=[color], 
                           linewidths=2.0, linestyles='--', alpha=0.8) 
            
            # 添加标签和箭头
            if cs.allsegs[0]:
                for seg in cs.allsegs[0]:
                    if len(seg) > 2:
                        mid_idx = len(seg)//2
                        point = seg[mid_idx]
                        
                        # 计算最近的网格点索引
                        x_idx = int((point[0] - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (grid_size-1))
                        y_idx = int((point[1] - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (grid_size-1))
                        
                        # 确保索引在有效范围内
                        x_idx = np.clip(x_idx, 0, grid_size-1)
                        y_idx = np.clip(y_idx, 0, grid_size-1)
                        
                        # 计算梯度
                        grad = np.gradient(z[:,:,neuron_idx])
                        grad_x_val = grad[1][y_idx, x_idx]
                        grad_y_val = grad[0][y_idx, x_idx]
                        
                        length = np.hypot(grad_x_val, grad_y_val)
                        if length > 0:
                            arrow_length = (self.xlim[1] - self.xlim[0]) * 0.1  # 增大箭头
                            dx = grad_x_val / length * arrow_length
                            dy = grad_y_val / length * arrow_length
                            ax.arrow(point[0], point[1], dx, dy, 
                                    head_width=0.1, head_length=0.15,  # 增大箭头尺寸
                                    fc=color, ec=color, alpha=0.8)

    def _plot_overlay_activation_boundaries(self, activations):
        """叠加绘制所有层的激活边界"""
        self.ax.clear()
        self.ax.set_xlim(self.xlim)
        self.ax.set_ylim(self.ylim)
        # 增大标题字体并调整间距
        self.ax.set_title('All Layers Activation Boundaries Overlay', pad=25,) 
        
        # 绘制训练数据点
        self.ax.scatter(self.examples[0][:200,0], self.examples[0][:200,1],
                  c='gray', alpha=0.3, s=10)  # 增大点尺寸和透明度
        
        grid_size = 400
        xx = torch.linspace(*self.xlim, grid_size)
        yy = torch.linspace(*self.ylim, grid_size)
        xx, yy = torch.meshgrid(xx, yy, indexing='ij')
        
        # 为每层绘制激活边界
        for layer_idx in range(self.num_layers):
            color = self.colors[layer_idx]
            layer_name = f'Layer {layer_idx+1}'
            
            # 第一层使用权重边界，其他层使用激活边界
            if layer_idx == 0:
                weights = self.model.hidden_layers[layer_idx].weight.data.cpu()
                biases = self.model.hidden_layers[layer_idx].bias.data.cpu()
                
                total_neurons = weights.shape[0]
                for i in range(total_neurons):
                    w1 = weights[i, 0].item()
                    w2 = weights[i, 1].item()
                    b = biases[i].item()
                    
                    # 计算与边界的交点
                    intersections = []
                    
                    # 左边界
                    y = (-w1 * self.xlim[0] - b) / w2
                    if self.ylim[0] <= y <= self.ylim[1]:
                        intersections.append((self.xlim[0], y))
                        
                    # 右边界
                    y = (-w1 * self.xlim[1] - b) / w2
                    if self.ylim[0] <= y <= self.ylim[1]:
                        intersections.append((self.xlim[1], y))
                        
                    # 下边界
                    x = (-w2 * self.ylim[0] - b) / w1
                    if self.xlim[0] <= x <= self.xlim[1]:
                        intersections.append((x, self.ylim[0]))
                        
                    # 上边界
                    x = (-w2 * self.ylim[1] - b) / w1
                    if self.xlim[0] <= x <= self.xlim[1]:
                        intersections.append((x, self.ylim[1]))
                    
                    # 绘制线段
                    if len(intersections) >= 2:
                        x_points = [p[0] for p in intersections[:2]]
                        y_points = [p[1] for p in intersections[:2]]
                        
                        self.ax.plot(x_points, y_points, 
                                  color=color, alpha=0.7, linewidth=1.5, linestyle='--')
            else:
                z = activations[layer_idx].reshape(grid_size, grid_size, -1).numpy()
                
                # 对每个神经元绘制激活边界
                for neuron_idx in range(z.shape[2]):
                    # 绘制等高线（仅显示激活值为0的边界）
                    cs = self.ax.contour(xx.numpy(), yy.numpy(), z[:,:,neuron_idx], 
                                       levels=[0], colors=[color], 
                                       linewidths=1.5, linestyles='--', alpha=0.7) 
            
            # 增大层标签字体并调整位置
            if layer_idx == 0:
                # 第一层显示在左上角
                self.ax.text(self.xlim[0] + 0.1, self.ylim[1] - 0.1, layer_name,
                          color=color,  fontweight='bold',
                          bbox=dict(facecolor='white', alpha=0.8))
            else:
                # 其他层显示在右侧，增加垂直间距
                self.ax.text(self.xlim[1] - 0.5, self.ylim[1] - 0.1 - layer_idx * 0.25, layer_name,
                          color=color,  fontweight='bold',
                          bbox=dict(facecolor='white', alpha=0.8))

    def plot(self, epoch, val_loss):
        """生成并保存当前状态的可视化"""
        # 设置图形大小（保持原有计算方式，仅调整宽高比例）
        fig_width = 10 * self.num_layers  # 每层增加一定宽度
        fig_height = 10  # 固定高度
        
        # 创建图形和子图（调整为水平排列）
        self.fig, self.axs = plt.subplots(
            1, self.num_layers,  # 修改为1行，num_layers列
            figsize=(fig_width, fig_height),  # 使用计算的图形大小
            gridspec_kw={
                'hspace': 0.1,  # 减小子图之间的垂直间距
                'wspace': 0.2,  # 调整子图之间的水平间距
            }
        )
        if self.num_layers == 1:
            self.axs = [self.axs]  # 确保axs始终是列表
        
        # 以下部分保持不变
        grid_size = 400
        x = torch.linspace(*self.xlim, grid_size)
        y = torch.linspace(*self.ylim, grid_size)
        xx, yy = torch.meshgrid(x, y, indexing='ij')
        grid_points = torch.stack([xx.ravel(), yy.ravel()], dim=1)
        
        activations = self._get_layer_activations(grid_points)
        
        assert len(activations) == self.num_layers, \
            f"激活值数量({len(activations)})与层数({self.num_layers})不匹配"
        
        if self.overlay_mode:
            self._plot_overlay_activation_boundaries(activations)
        else:
            for i in range(self.num_layers):
                if i == 0:
                    weights = self.model.hidden_layers[i].weight.data.cpu()
                    biases = self.model.hidden_layers[i].bias.data.cpu()
                    self._plot_input_layer(self.axs[i], i, weights, biases)
                else:
                    self._plot_hidden_layer(self.axs[i], i, activations[i])
                
                self.axs[i].set_aspect('equal')
        
        title = f'Epoch: {epoch + 1}'
        if val_loss is not None:
            title += f'\nValidation Loss: {val_loss:.4f}'
        else:
            title += f'\nValidation Loss: unknown'
        self.fig.suptitle(title, y=0.99)
        
        self.fig.savefig(
            os.path.join(self.save_dir, f"frame_{self.frame_count:04d}.png"),
            bbox_inches='tight',
            dpi=self.dpi,
            facecolor='white'
        )
        plt.close(self.fig)
        self.frame_count += 1

    def create_animation(self, output_path='animation.mp4', fps=10, animation_size=(1600, 800)):
        """生成最终动画（增大尺寸）"""
        fig, ax = plt.subplots(figsize=(animation_size[0]/100, animation_size[1]/100), dpi=100)
        plt.axis('off')
        
        def update(frame):
            ax.clear()
            ax.axis('off')
            frame_path = os.path.join(self.save_dir, f"frame_{frame:04d}.png")
            img = plt.imread(frame_path)
            ax.imshow(img)
            return ax,

        # 获取有效帧数
        num_frames = len([f for f in os.listdir(self.save_dir) if f.endswith('.png')])
        
        ani = FuncAnimation(fig, update, frames=num_frames,
                            interval=1000//fps, blit=True)
        ani.save(output_path, writer='ffmpeg', fps=fps, dpi=100)
        plt.close()


class CustomHiddenLayerNN(nn.Module):
    def __init__(self, input_size=1, hidden_sizes=[10], output_size=1, activation="ReLU", classification=False, hidden_layer_type="Norm"):
        """
        自定义多层神经网络
        
        参数:
            input_size: 输入维度
            hidden_sizes: 列表，包含每层隐藏层的神经元数量，如[10,20]表示两层，第一层10个神经元，第二层20个
            output_size: 输出维度
            activation: 激活函数类型，支持"ReLU"和"PaReLU"
        """
        super(CustomHiddenLayerNN, self).__init__()
        self.hidden_sizes = hidden_sizes
        self.num_layers = len(hidden_sizes)
        self.activation = activation
        self.core_parameters_list = nn.ParameterList()
        self.canning = False
        self.history = None
        self.classification = classification
        self.hidden_layer_type = hidden_layer_type
        
        # 创建隐藏层
        self.hidden_layers = nn.ModuleList()
        layer_sizes = [input_size] + hidden_sizes
        
        if self.hidden_layer_type == "Norm":
            for i in range(self.num_layers):
                self.hidden_layers.append(NN.NormalizedLinear(layer_sizes[i], layer_sizes[i+1]))
        else:
            for i in range(self.num_layers):
                self.hidden_layers.append(NN.NormalizedLinear(layer_sizes[i], layer_sizes[i+1], normalize=False))
        
        # 创建输出层
        self.output_layer = nn.Linear(hidden_sizes[-1], output_size)
        if self.classification:
            self.softmax = nn.Softmax(dim=1)
        # 激活函数
        self.relu = NN.Custom_ReLU()

    def forward(self, x):
        if self.canning:
            history = {"x": x.detach()}
        
        current_input = x
        
        if self.activation == "ReLU":
            for i, layer in enumerate(self.hidden_layers):
                a = layer(current_input)
                current_input = self.relu(a)
                if self.canning:
                    history[f"hidden_input_{i}"] = a.detach()
                    history[f"hidden_output_{i}"] = current_input.detach()
            
            output = self.output_layer(current_input)
        
        else:
            raise ValueError("Wrong function activation!")
        
        if self.canning:
            history["output"] = output.detach()
            self.history = history       
        if self.classification:
            output=self.softmax(output)
        return output

    def initialize_biases_for_activation(self, traindata, threshold=0.0):
        """
        逐层初始化神经网络的偏置，确保每层至少有一个神经元在随机输入下被激活
        
        参数:
            model: 神经网络模型
            traindata: 训练数据集 (inputs, outputs)
            threshold: 激活阈值，超过此值视为"激活"
        """
        inputs, _ = traindata
        self.eval()  # 设置为评估模式
        
        for layer_idx, layer in enumerate(self.hidden_layers):

            # 获取当前层的权重和偏置
            weight = layer.weight
            bias = layer.bias
            for neuron_idx in range(bias.shape[0]):
                # 随机选择一个训练样本
                random_idx = np.random.randint(0, len(inputs))
                sample = inputs[random_idx:random_idx+1]  # 保持批次维度
                
                # 前向传播到当前层
                for i in range(layer_idx):
                    sample = self.hidden_layers[i](sample)
                    sample = self.relu(sample)
                
                # 计算激活值 (不使用偏置)
                activation_without_bias = torch.matmul(sample, weight.t())

                # 计算需要的偏置值，使得激活值达到阈值
                bias_value = threshold - activation_without_bias[0, neuron_idx].item()
                bias.data[neuron_idx] = bias_value

    
    def visualize_activations(self, val_set, new_can=True):
        """可视化激活值"""
        if new_can:
            self.canning = True
            _ = self.forward(val_set[0])
            self.canning = False
        else:
            if self.history is None:
                print("No valuable history")
                return  

        last_batch = self.history
        x_vals = last_batch["x"].squeeze().cpu().numpy()
        
        # 先绘制每层的输入和输出（每层单独一个图）
        for i in range(self.num_layers):
            plt.figure(figsize=(16, 6))
            
            # 隐藏层输入
            plt.subplot(1, 2, 1)
            hidden_input = last_batch[f"hidden_input_{i}"].cpu().numpy()
            for j in range(hidden_input.shape[1]):
                plt.plot(x_vals, hidden_input[:, j], label=f"Neuron {j}")
            plt.title(f"Layer {i+1} Inputs")
            plt.xlabel("Input Value")
            plt.ylabel("Activation")
            
            # 隐藏层输出
            plt.subplot(1, 2, 2)
            hidden_output = last_batch[f"hidden_output_{i}"].cpu().numpy()
            for j in range(hidden_output.shape[1]):
                plt.plot(x_vals, hidden_output[:, j])
            plt.title(f"Layer {i+1} Outputs")
            plt.xlabel("Input Value")
            plt.ylabel("Activation")
            
            plt.tight_layout()
            plt.show()
        
        # 单独绘制最终输出和误差
        plt.figure(figsize=(16, 6))
        
        # 最终输出
        plt.subplot(1, 2, 1)
        plt.plot(x_vals, last_batch["output"].cpu().numpy(), label="Network Output")
        plt.plot(val_set[0].cpu().numpy(), val_set[1].cpu().numpy(), label="Ground Truth")
        plt.title("Final Output")
        plt.xlabel("Input Value")
        plt.ylabel("Output Value")
        plt.legend()
        
        # 最终误差
        plt.subplot(1, 2, 2)
        plt.plot(x_vals, torch.abs(last_batch["output"].cpu() - val_set[1].cpu()).numpy(), label="Output error")
        plt.title("Final error")
        plt.xlabel("Input Value")
        plt.ylabel("Error")
        plt.legend()
        
        plt.tight_layout()
        plt.show()

def find_near(x, k=2):

    abs_x = torch.abs(x)  # 计算绝对值

    # 找到每行绝对值最小的两个值的索引
    _, min_abs_indices = torch.topk(-abs_x, k=2, dim=1)  # 用 -abs_x 找最小的两个绝对值

    # 构造全零张量，并填充绝对值最小的两个原始值
    result = torch.zeros_like(x)
    result.scatter_(dim=1, index=min_abs_indices, src=x.gather(1, min_abs_indices))

    return result   


def decay_coeffcient(epoch, num_epoch):
    return max(1 - epoch/num_epoch)




def train_on_2d_multi_layer(
        activation="ReLU",
        hidden_sizes=[20],
        num_epochs=200,
        show_interval=1,
        mapping_interval=1,
        learning_rate=0.02,
        learning_ratio=0.2,
        batch_size=128,
        momentum=0.9,
        gamma_for_scheduler=0.8,
        step_size_for_scheduler=20,
        T_multi=1,
        verbose=True,
        train_method={"requires_grad": True, "beta": 0.0},
        schedular_type = "decay",
        product_animation=False,
        overlay_mode = False,
        Norm=True,
        draw=True
):
    # Prepare model and tools
    hidden_layer_type = "Norm" if Norm else "not norm"
    model = CustomHiddenLayerNN(2, hidden_sizes, 1, activation=activation, hidden_layer_type=hidden_layer_type)
    model.initialize_biases_for_activation(train_set_2D)

    if product_animation:
        # 创建可视化工具
        visualizer = ActivationBoundaryVisualizerUniversal(
            model=model,
            examples=train_set_2D,
            xlim=(-2, 2),
            ylim=(-2, 2),
            overlay_mode=overlay_mode
)
    
    # 设置所有隐藏层bias的requires_grad
    for layer in model.hidden_layers:
        if hasattr(layer, 'bias') and layer.bias is not None:
            layer.bias.requires_grad = train_method["requires_grad"]
    
    model.canning = False
    criterion = nn.MSELoss()

    # Separate weights and bias parameters for all layers
    weight_params = []
    bias_params = []
    for name, param in model.named_parameters():
        if 'bias' in name:
            bias_params.append(param)
        else:
            weight_params.append(param)
    
    optimizer = NN.CustomSGD([
        {'params': weight_params, 'lr': learning_rate, 'momentum': momentum, 'clip_value': 1},
        {'params': bias_params, 'lr': learning_rate*learning_ratio, 'momentum': momentum, 'clip_value': 1}
    ])
   
    if schedular_type=="period":
        scheduler = NN.CosineAnnealingWarmRestarts(
            optimizer, 
            T_0=step_size_for_scheduler,
            T_mult=T_multi,
            eta_min=1e-5,
            coefficient=gamma_for_scheduler
        )
    elif schedular_type=="decay":
        scheduler=optim.lr_scheduler.StepLR(optimizer,step_size=step_size_for_scheduler, gamma=gamma_for_scheduler)
    else:
        print("Wrrong schedular type!")

    # Prepare data
    train_data, train_labels = train_set_2D
    val_data, val_labels = val_set_2D

    # Make DataLoader
    train_dataset = TensorDataset(train_data, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # 存储loss和参数变化
    val_losses = []
    run_losses = []
    mapping_lrs = []
    bp_lrs_weights = []
    bp_lrs_biases = []
    
    # 存储每层的移动情况 (修改为存储每层的偏置变化)
    moves = [[] for _ in range(len(model.hidden_layers))]

    start_time = time.time()

    # 初始化move记录 (仅记录偏置)
    for i, layer in enumerate(model.hidden_layers):
        if hasattr(layer, 'bias') and layer.bias is not None:
            moves[i].append(layer.bias.data.clone().detach().cpu().numpy().tolist())

    # min_lr_bias = train_method["beta"]/3
    # max_lr_bias_epoch = num_epochs/3
    # max_lr_bias = train_method["beta"]

    # 训练循环
    for epoch in range(num_epochs):
        
        if product_animation==True:
            # 每次迭代绘制一张决策边界图
            visualizer.plot(epoch, None)

        model.train()
        total_loss = 0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        scheduler.step()
        bp_lrs_weights.append(optimizer.param_groups[0]['lr']) 
        bp_lrs_biases.append(optimizer.param_groups[1]['lr'])

        # ============= 偏置训练功能 =================
        if (epoch+1) % mapping_interval == 0 and train_method["beta"] != 0:
            model.eval()
            with torch.no_grad():
                outputs = model(inputs)
                # batch_losses = torch.sqrt(torch.abs(targets - outputs).view(-1,1))
                batch_losses = torch.abs(targets - outputs).view(-1,1)
                
                for i, layer in enumerate(model.hidden_layers):
                    if hasattr(layer, 'bias') and layer.bias is not None:
                        # 获取该层的激活值
                        distances_a = layer.history if layer.history is not None else None
                        
                        if distances_a is not None:
                            near_distances_a = find_near(distances_a, 2)

                            powered_distances = batch_losses * near_distances_a
                            delta = torch.sum(powered_distances, dim=0)
                            mask = near_distances_a != 0
                            sum_power = (batch_losses * mask).sum(dim=0) + 1e-6
                            delta /= - sum_power
                            
                            # 计算lr_bias
                            # lr_bias = min_lr_bias + epoch/max_lr_bias_epoch*(max_lr_bias-min_lr_bias) if epoch < max_lr_bias_epoch else max_lr_bias - (epoch-max_lr_bias_epoch)/(num_epochs-max_lr_bias_epoch)*(max_lr_bias-0)
                            lr_bias = train_method["beta"]
                            if schedular_type=="period":
                                coefficient_of_sechdular = scheduler.coefficient**(scheduler.counter)
                                lr_bias *= (1 - (optimizer.param_groups[0]['lr']/(coefficient_of_sechdular*learning_rate))) * coefficient_of_sechdular
                            else:
                                lr_bias *=  0.6**(np.log(optimizer.param_groups[0]['lr']/learning_rate)/np.log(0.7))

                            # 更新偏置
                            layer.bias.data += lr_bias * delta
                        else:
                            print("Cant calculate distance because model.history is None")
                
                mapping_lrs.append(lr_bias)
        
        # 记录每层的偏置变化
        for i, layer in enumerate(model.hidden_layers):
            if hasattr(layer, 'bias') and layer.bias is not None:
                moves[i].append(layer.bias.data.clone().detach().cpu().numpy().tolist())
        
        # =================== 显示功能 ====================
        val_outputs = model(val_data)
        val_loss = criterion(val_outputs, val_labels)
        run_losses.append((total_loss/len(train_loader)))
        val_losses.append(val_loss.detach().item())
        
        if (epoch+1) % show_interval == 0:
            model.eval()
            with torch.no_grad():
                if verbose:
                    print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {total_loss/len(train_loader):.4f}, Val Loss: {val_loss.item():.4f}')

    # 可视化结果
    if draw:
        NN.visualize_losses(run_losses, val_losses)

        end_time = time.time()
        training_duration = end_time - start_time
        print(f"训练时长: {training_duration} 秒")

        if product_animation==True:
            # 绘制最后一张决策便截图然后生成animation
            visualizer.plot(epoch, val_loss)
            visualizer.create_animation(output_path="animation_"+str(start_time)+".mp4")


        # 创建一个大图包含所有层的偏置变化
        plt.figure(figsize=(20, 6 * len(model.hidden_layers)))

        # 为每一层创建单独的子图
        for i, move in enumerate(moves):
            plt.subplot(len(model.hidden_layers), 1, i+1)
            
            # 转置数据以便绘制每个神经元的变化曲线
            move_array = np.array(move).T  # shape: (num_neurons, num_epochs)
            
            # 绘制该层所有神经元的偏置变化
            for j in range(move_array.shape[0]):
                plt.plot(move_array[j], label=f'Neuron {j}')
            
            plt.title(f'Layer {i+1} Bias Changes ({model.hidden_layers[i].bias.shape[0]} neurons)')
            plt.xlabel('Epoch')
            plt.ylabel('Bias Value')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, linestyle='--', alpha=0.7)
        
        plt.tight_layout(pad=3.0)
        
        # 创建第二个大图包含学习率变化
        plt.figure(figsize=(20, 12))
        
        # 绘制学习率变化
        plt.subplot(2, 1, 1)
        plt.plot(mapping_lrs, color='tab:orange', linewidth=2)
        plt.title('Bias Adjustment Learning Rate Schedule')
        plt.xlabel('Steps')
        plt.ylabel('LR')
        plt.grid(True, linestyle='--', alpha=0.7)

        # 绘制BP学习率变化
        plt.subplot(2, 1, 2)
        plt.plot(bp_lrs_weights, color='tab:green', linewidth=2, label='Weights LR')
        plt.plot(bp_lrs_biases, color='tab:blue', linewidth=2, label='Biases LR')
        plt.title('BP Learning Rate Schedule')
        plt.xlabel('Steps')
        plt.ylabel('LR')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.tight_layout(pad=3.0)
        plt.show()

    return model, val_losses[-1]


def run_experiment2d(beta_values, num_runs=1, num_epochs=1000):
    """
    运行实验并收集两种硬正则化场景的数据，以及无正则化BP的基准数据
    
    参数:
    beta_values: 要测试的Mapping学习率列表
    num_runs: 每种场景的独立训练次数
    num_epochs: 训练轮数
    
    返回:
    results: 包含两种场景结果的字典
    baseline_error: 无正则化BP(beta=0)的平均误差
    """
    results = {
        "with_norm": [],           # 硬正则化+无BP
        "with_norm_BP": [],        # 硬正则化+BP
    }
    
    # 单独计算无正则化BP(beta=0)的基准误差
    baseline_losses = []
    print("Calculating baseline error (Norm=False, requires_grad=True, beta=0)...")
    for run in range(num_runs):
        _, loss = train_on_2d_multi_layer(
            activation="ReLU",
            hidden_sizes=[20, 5, 5],
            num_epochs=num_epochs,
            show_interval=int(num_epochs/25),
            mapping_interval=int(num_epochs/50+1),
            learning_rate=0.02,
            learning_ratio=1.0,
            batch_size=128,
            momentum=0.9,
            gamma_for_scheduler=0.7,
            step_size_for_scheduler=num_epochs//10,
            T_multi=1,
            verbose=False,
            train_method={"requires_grad": True, "beta": 0},
            Norm=False,
            draw=False
        )
        baseline_losses.append(loss)
    baseline_error = np.mean(baseline_losses)
    print(f"Baseline error: {baseline_error:.6f}")
    
    # 运行硬正则化相关的两个场景
    for beta in tqdm(beta_values, desc="测试beta值"):
        # 场景1: 硬正则化+无BP (requires_grad=False)
        with_norm_losses = []
        for run in range(num_runs):
            _, loss = train_on_2d_multi_layer(
                activation="ReLU",
                hidden_sizes=[20, 5, 5],
                num_epochs=num_epochs,
                show_interval=int(num_epochs/25),
                mapping_interval=int(num_epochs/50+1),
                learning_rate=0.02,
                learning_ratio=1.0,
                batch_size=128,
                momentum=0.9,
                gamma_for_scheduler=0.7,
                step_size_for_scheduler=num_epochs//10,
                T_multi=1,
                verbose=False,
                train_method={"requires_grad": False, "beta": beta},
                Norm=True,
                draw=False
            )
            with_norm_losses.append(loss)
        results["with_norm"].append(with_norm_losses)
        
        # 场景2: 硬正则化+BP (requires_grad=True)
        with_norm_bp_losses = []
        for run in range(num_runs):
            _, loss = train_on_2d_multi_layer(
                activation="ReLU",
                hidden_sizes=[20, 5, 5],
                num_epochs=num_epochs,
                show_interval=int(num_epochs/25),
                mapping_interval=int(num_epochs/50+1),
                learning_rate=0.02,
                learning_ratio=1.0,
                batch_size=128,
                momentum=0.9,
                gamma_for_scheduler=0.7,
                step_size_for_scheduler=num_epochs//10,
                T_multi=1,
                verbose=False,
                train_method={"requires_grad": True, "beta": beta},
                Norm=True,
                draw=False
            )
            with_norm_bp_losses.append(loss)
        results["with_norm_BP"].append(with_norm_bp_losses)
    
    return results, beta_values, baseline_error


def plot_results_2D(results, beta_values, baseline_error, save_path="figure_4.png", 
                 scenario_labels={
                    "with_norm": "Hard Normalization (no BP)",
                    "with_norm_BP": "Hard Normalization + BP"}
    ):
    """
    绘制硬正则化场景曲线及无正则化BP的基准线
    
    参数:
    results: 实验结果字典
    beta_values: 测试的beta值列表
    baseline_error: 无正则化BP的平均误差
    save_path: 图表保存路径
    """
    # 计算硬正则化场景的平均误差
    stats = {}
    for scenario in results:
        means = [np.mean(runs) for runs in results[scenario]]
        stats[scenario] = {"means": means}
    
    # 设置图表样式
    plt.figure(figsize=(12, 8))
    plt.style.use('seaborn-v0_8-whitegrid')
    
    colors = ['#1f77b4', '#ff7f0e']
    markers = ['o', 's']
    linewidths = 2.5
    
    line_styles = ['-', ':']
    # 绘制硬正则化场景曲线
    for i, scenario in enumerate(results.keys()):
        means = stats[scenario]["means"]
        plt.plot(beta_values, means, 
                marker=markers[i], linestyle=line_styles[i], 
                label=scenario_labels[scenario], 
                color=colors[i], 
                linewidth=linewidths, 
                markersize=8,
                zorder=3)
    
    # 添加无正则化BP的基准线
    plt.axhline(y=baseline_error, 
                color='#919292', linestyle='--', 
                label='Standerd BP without Mapping or Normalization',
                linewidth=2, zorder=2)
    
    # 添加图表元素
    plt.xlabel('Mapping Learning Rate')
    plt.ylabel('Average Final MES Loss')
    plt.title('Effect of BP with Hard Regularization on Fitting Error (2D approximation)')
    plt.grid(True, linestyle='--')
    plt.legend(loc='best')
    plt.tight_layout()
    
    # 标记基准线数值
    plt.text(0.01, baseline_error * 1.05, 
             f'Baseline: {baseline_error:.4f}',
            color='#919292',
             bbox=dict(facecolor='white', alpha=0.8))
    
    # 保存图表
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return stats



import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

def run_single_experiment(train_params):
    return train_on_2d_multi_layer(**train_params)[1]

def run_experiment2d_parallel(beta_values, num_runs=1, num_epochs=1000, max_workers=18):
    results = {
        "with_norm": [],
        "with_norm_BP": [],
    }

    # === Baseline ===
    print("Calculating baseline error (Norm=False, requires_grad=True, beta=0)...")
    baseline_params = {
        "activation": "ReLU",
        "hidden_sizes": [20, 5, 5],
        "num_epochs": num_epochs,
        "show_interval": int(num_epochs/25),
        "mapping_interval": int(num_epochs/50+1),
        "learning_rate": 0.02,
        "learning_ratio": 1.0,
        "batch_size": 128,
        "momentum": 0.9,
        "gamma_for_scheduler": 0.7,
        "step_size_for_scheduler": num_epochs // 10,
        "T_multi": 1,
        "verbose": False,
        "train_method": {"requires_grad": True, "beta": 0},
        "Norm": False,
        "draw": False
    }

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        baseline_futures = [executor.submit(run_single_experiment, baseline_params) for _ in range(num_runs)]
        baseline_losses = [f.result() for f in tqdm(as_completed(baseline_futures), total=num_runs, desc="Baseline")]
    baseline_error = np.mean(baseline_losses)
    print(f"Baseline error: {baseline_error:.6f}")

    # === Loop over beta values for two scenarios ===
    for beta in tqdm(beta_values, desc="Testing beta values"):
        param_list_with_norm = []
        param_list_with_norm_bp = []

        for _ in range(num_runs):
            base_params = {
                "activation": "ReLU",
                "hidden_sizes": [20, 5, 5],
                "num_epochs": num_epochs,
                "show_interval": int(num_epochs/25),
                "mapping_interval": int(num_epochs/50+1),
                "learning_rate": 0.02,
                "learning_ratio": 0.5,
                "batch_size": 128,
                "momentum": 0.9,
                "gamma_for_scheduler": 0.7,
                "step_size_for_scheduler": num_epochs // 10,
                "T_multi": 1,
                "verbose": False,
                "Norm": True,
                "draw": False
            }

            # Scenario 1: Norm + no BP
            p1 = base_params.copy()
            p1["train_method"] = {"requires_grad": False, "beta": beta}
            param_list_with_norm.append(p1)

            # Scenario 2: Norm + BP
            p2 = base_params.copy()
            p2["train_method"] = {"requires_grad": True, "beta": beta}
            param_list_with_norm_bp.append(p2)

        # 并发执行
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures1 = [executor.submit(run_single_experiment, p) for p in param_list_with_norm]
            futures2 = [executor.submit(run_single_experiment, p) for p in param_list_with_norm_bp]

            losses1 = [f.result() for f in tqdm(as_completed(futures1), total=num_runs, desc=f"Norm beta={beta}")]
            losses2 = [f.result() for f in tqdm(as_completed(futures2), total=num_runs, desc=f"Norm+BP beta={beta}")]

        results["with_norm"].append(losses1)
        results["with_norm_BP"].append(losses2)

    return results, beta_values, baseline_error

if __name__ == "__main__":
    # 设置实验参数
    num_epochs = 1000  # 训练轮数
    num_runs = 20      # 每种场景的独立训练次数
    beta_values_2D = [0, 
                    0.2, 0.4, 0.6, 0.8, 
                    1.0]  # 仅测试硬正则化场景的beta值

    scenario_labels = {
        "with_norm": "Mapping Bias Training",
        "with_norm_BP": "BP and Mapping Joint Bias Training "
    }

    # 运行实验
    print(f"Starting experiment with {num_runs} independent runs per scenario...")
    results_2D, beta_values_2D, baseline_error_2D = run_experiment2d_parallel(beta_values_2D, num_runs, num_epochs, max_workers=20)

    # 绘制并保存结果
    print("Plotting results...")
    stats = plot_results_2D(results_2D, beta_values_2D, baseline_error_2D, "figure_5.png", scenario_labels=scenario_labels)

    # 打印统计结果
    print("\nExperiment Results:")
    for scenario, data in stats.items():
        print(f"\n{scenario_labels[scenario]}:")
        for i, (beta, mean) in enumerate(zip(beta_values_2D, data["means"])):
            print(f"  beta={beta:.3f}: mean error={mean:.4f}")