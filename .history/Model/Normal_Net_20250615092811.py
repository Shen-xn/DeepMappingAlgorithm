import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.autograd import Function
from torch.optim import Optimizer
import warnings
import torch.nn.init as init

"""
====================================================== 定义线性层和其Function ===========================================================
"""

# ==================== SVLCU ==================== #

class SVLCUFunction(Function):
    @staticmethod
    def forward(ctx, input, d1, d2):
        # 保存输入和参数用于反向传播
        ctx.save_for_backward(input, d1, d2)
        # 实现 SVLCU 公式
        positive_part = torch.max(input, torch.tensor(0., device=input.device))
        negative_part = torch.max(-input, torch.tensor(0., device=input.device))
        output = d1 * positive_part + d2 * negative_part
        return output

    @staticmethod
    def backward(ctx, grad_output):
        # 获取保存的输入和参数
        input, d1, d2 = ctx.saved_tensors
        # 计算正向传播中的正部分和负部分
        positive_mask = (input > 0).float()
        negative_mask = (input < 0).float()

        # 计算输入的梯度
        grad_input = d1 * positive_mask + d2 * (-negative_mask)
        grad_input = grad_input * grad_output

        # 计算 d1 的梯度
        positive_part = torch.max(input, torch.tensor(0., device=input.device))
        grad_d1 = torch.sum(positive_part * grad_output)

        # 计算 d2 的梯度
        negative_part = torch.max(-input, torch.tensor(0., device=input.device))
        grad_d2 = torch.sum(negative_part * grad_output)

        return grad_input, grad_d1, grad_d2


class SVLCU(nn.Module):
    def __init__(self):
        super(SVLCU, self).__init__()
        # 初始化可训练参数 d1 和 d2
        self.d1 = nn.Parameter(torch.tensor(-1.))
        self.d2 = nn.Parameter(torch.tensor(1.))

    def forward(self, input):
        return SVLCUFunction.apply(input, self.d1, self.d2)
    
# ==================== 补偿的fc ==================== #
class CombinedFunction(Function):
    @staticmethod
    def forward(ctx, 
               input,  # O_k_minus1
               weight, bias, 
               prev_layer_info,  # 存储前一层信息的元组 (O_k_minus2_with_bias, A_k_minus1, activation_fn_k_minus1)
               use_grad_norm=False, gamma=None, use_noise=False, do_combination=True):  # 定义这一块的正向传播过程
        """
        输入 input: (batch_size, input_dim + 1)
        权重 weight: (output_dim, input_dim + 1)
         prev_layer_info: 元组包含：
            O_prev_prev_with_bias: 前前层输出（带偏置）
            A_prev: 前一层激活前输出
            activation_fn: 前一层使用的激活函数
        ctx的作用见注释
        """

        # 添加本层偏置
        ctx.bias = int(bias)
        O_k_minus1_with_bias = torch.cat([
            torch.ones(input.size(0), ctx.bias, device=input.device),
            input
        ], dim=1)

        # 保存反向传播需要的中间变量
        ctx.save_for_backward(O_k_minus1_with_bias, weight)
        ctx.prev_layer_info = prev_layer_info  # O_k_minus2_with_bias, A_k_minus1, activation_fn_k_minus1
        ctx.use_grad_norm = use_grad_norm
        ctx.gamma = gamma
        ctx.use_noise = use_noise
        ctx.do_combination = do_combination

        # 返回输出
        return torch.mm(O_k_minus1_with_bias, weight.t())

    
    @ staticmethod
    def backward(ctx, delta_k):
        """
        重构后的反向传播流程，包含：
        - 梯度补偿机制
        - 梯度归一化
        - 激活函数导数处理
        """
        # ==================== 初始化阶段 ====================
        # 从上下文中恢复前向传播保存的变量
        O_k_minus1_with_bias, weight = ctx.saved_tensors
        O_k_minus2_with_bias, A_k_minus1, activation_fn_k_minus1 = ctx.prev_layer_info

        # 初始化所有可能返回的梯度变量
        grad_O_k_minus1, grad_weight = None, None
        batch_size = delta_k.size(0)

        # ==================== 核心计算流程 ====================
        try:
            # ------ 模块 1: 前层梯度计算 ------
            if ctx.needs_input_grad[0]:
                grad_O_k_minus1 = torch.mm(delta_k, weight)  # 全量梯度
                grad_O_k_minus1 = grad_O_k_minus1[:, ctx.bias:]          # 去除偏置部分

            # ------ 模块 2: 补偿计算和采取补偿------
            if ctx.do_combination:
                with torch.enable_grad():
                    # 保留计算图的情况下计算激活导数
                    A_k_minus1 = A_k_minus1.detach().requires_grad_(True)
                    activated = activation_fn_k_minus1(A_k_minus1)
                    f_prime = torch.autograd.grad(
                        outputs=activated,
                        inputs=A_k_minus1,
                        grad_outputs=torch.ones_like(activated),
                        create_graph=torch.is_grad_enabled(),
                        retain_graph=True
                    )[0]
                
                # 计算上一层的delta（误差提前传播通过非线性激活单元）
                delta_k_minus1 = grad_O_k_minus1 * f_prime

                # 范数计算
                norms_O_k_minus1 = torch.norm(O_k_minus1_with_bias, dim=1, keepdim=True).square()
                norms_O_k_minus2 = torch.norm(O_k_minus2_with_bias, dim=1, keepdim=True).square()

                # 梯度归一化
                if ctx.use_grad_norm is not None:
                    # grad_output = grad_output / (norms_O_prev.view(-1, 1))
                    norm_coeff_for_combination = norms_O_k_minus1
                else:
                    norm_coeff_for_combination = 1
                    
                # 防御性编程
                required_tensors = [O_k_minus2_with_bias, f_prime, delta_k_minus1]
                if any(t is None for t in required_tensors):
                    missing = [name for name, t in zip(['O_prev_prev', 'f_prime', 'delta_k_minus1'], required_tensors) if t is None]
                    raise RuntimeError(f"梯度补偿所需参数缺失: {missing}")

                # 计算 O_k 的变化量
                delta_O_predicted = torch.cat([
                    torch.zeros(batch_size, ctx.bias, 
                            dtype=delta_k.dtype,
                            device=delta_k.device),
                    (- norms_O_k_minus2 * delta_k_minus1) * f_prime
                ], dim=1)

                # 补偿项计算
                compensation = - torch.mm(delta_O_predicted, weight.t()) / norms_O_k_minus1

                # 噪声注入
                if ctx.use_noise:
                    noise = (torch.rand_like(compensation) * 2) - 1  # [-1, 1]
                    compensation += noise*compensation


                # if compensation.size() == (64, 1) and torch.rand(size=(1,)).item() > 0.8:
                #     print(delta_k[20], compensation[20])
                #     print(torch.max(torch.mm(O_k_minus1_with_bias, weight.t())))
                #     print()

                # 采用补偿
                delta_k = (delta_k + ctx.gamma * compensation)
                

            #  ------ 模块 3: 权重梯度计算------
            grad_weight = torch.mm(delta_k.t(), O_k_minus1_with_bias)

        except Exception as e:
            # 异常处理
            print(f"反向传播失败: {str(e)}")
            raise


        # ----- 梯度返回 -----
        return (
            grad_O_k_minus1 if ctx.needs_input_grad[0] else None,
            grad_weight,
            None,  # bias_grad (已合并处理)
            None, None, None, None, None, None  # 非张量参数梯度
        )
    

# 自定义线性层
class CombinedLinear(nn.Module):
    def __init__(self, input_dim, output_dim, bias=1, use_grad_norm=False, gamma=1, use_noise=False):
        super().__init__()
        # 层超参数
        self.use_grad_norm = use_grad_norm
        self.gamma = gamma
        self.bias = bias
        self.use_noise = use_noise

        # 创建权重矩阵并初始化(output_dim, input_dim + 1)
        self.weight = nn.Parameter(torch.Tensor(output_dim, input_dim + self.bias))  # 权重矩阵包含偏置项
        nn.init.normal_(self.weight, mean=0, std=0.1)  # 初始化权重

    def forward(self, o_k, prev_layer_info=(None, None, None), do_combination=False):
        # 保证输入 x 的形状: (batch_size, input_dim)
        x_dim = o_k.dim()
        if x_dim != 2:
            if x_dim == 1:
                o_k.view(1, -1)
            else:
                raise Exception(f'Expected x dimension: 2 or 1, but got dimensioin {o_k.dim()}')
        # 计算输出: (batch_size, output_dim) = (batch_size, input_dim + 1)*(output_dim, input_dim + 1).T, 同时定义这个过程的逆传播过程，见CombinedLinearFunction类，
        # 输入向量x中的1我们会在function内部添加

        return CombinedFunction.apply(o_k, self.weight, self.bias, prev_layer_info, self.use_grad_norm, self.gamma, self.use_noise, do_combination)


# ========== 带有归一化约束的线形层（使用投影梯度下降）==========
class Normalized_linear_function(Function):
    @staticmethod
    def forward(ctx, input, weight, bias=None):
        # 存储输入和权重用于反向传播
        ctx.save_for_backward(input, weight, bias)
        # 线性变换
        output = input.mm(weight.t())
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors

        # 计算输入的梯度
        grad_input = grad_output.mm(weight)

        # 计算权重的梯度
        grad_weight = grad_output.t().mm(input)

        # # 梯度投影：确保权重更新后仍然满足归一化条件
        # with torch.no_grad():
        #     grad_weight = grad_weight - (weight * (grad_weight * weight).sum(dim=1, keepdim=True))

        # 计算偏置的梯度
        if bias is not None:
            grad_bias = grad_output.sum(0)
        else:
            grad_bias = None

        return grad_input, grad_weight, grad_bias


class NormalizedLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, normalize=True):
        super(NormalizedLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.normalize = normalize
        # Xavier initialization
        weight = torch.Tensor(out_features, in_features)
        init.xavier_normal_(weight)  # 行归一化
        self.weight = nn.Parameter(
            nn.functional.normalize(weight, p=2, dim=1)
        )
        self.history = None
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features), requires_grad=True)
            # init.zeros_(self.bias)
            nn.init.uniform_(self.bias, a=-0.1, b=0.1)
        else:
            self.register_parameter('bias', None)
            
    def normalize_weights(self):
        # 强行对每个神经元的权重进行归一化
        self.weight.data = nn.functional.normalize(self.weight.data, p=2, dim=1)

    def check_norm(self):
        with torch.no_grad():
            weight = self.weight.data.detach()
            norm = (weight*weight).sum(dim=1, keepdim=True)
            return(norm)

    def forward(self, input):
        if self.normalize:
            self.normalize_weights() # 每次强制归一化权重
        output = Normalized_linear_function.apply(input, self.weight, self.bias)  
        self.history = output
        return output
    


#====================导师的AnReLU激活函数==========================
class Analog_ReLU_Function(Function):
    @staticmethod
    def forward(ctx, x, p, bias, c, d, q):
        # 保存正向传播所需中间变量
        ctx.save_for_backward(x, p, bias, c, d, q)
        
        # 计算核心公式（向量化版本）
        a_plus_q = x + q.unsqueeze(0)  # 广播机制 (batch, hidden) + (1, hidden)
        c_term = c.unsqueeze(0) * a_plus_q  # (batch, hidden)
        max_term = 2 * torch.clamp_min(c_term, 0.0)
        nonlinear = d.unsqueeze(0) * (max_term - c_term)  # (batch, hidden)
        
        # 最终输出 (broadcast p and bias)
        output = p.unsqueeze(0) * x + bias.unsqueeze(0) + nonlinear
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, p, bias, c, d, q = ctx.saved_tensors
        
        # 初始化梯度
        grad_x = grad_p = grad_bias = grad_c = grad_d = grad_q = None
        
        # 输入梯度计算 (batch, hidden)
        mask = (c.unsqueeze(0) * (x + q.unsqueeze(0)) > 0).float()  # (batch, hidden)
        grad_nonlinear_part = grad_output * d.unsqueeze(0) * (2 * mask - 1) * c.unsqueeze(0)
        grad_x = grad_output * p.unsqueeze(0) + grad_nonlinear_part  # (batch, hidden)
        
        # 参数梯度计算（沿batch维度求和）
        if ctx.needs_input_grad[1]:  # p
            grad_p = torch.sum(grad_output * x, dim=0)  # sum over batch
        if ctx.needs_input_grad[2]:  # bias
            grad_bias = torch.sum(grad_output, dim=0)   # sum over batch
        if ctx.needs_input_grad[4]:  # d
            term = (2 * torch.clamp_min(c.unsqueeze(0)*(x+q.unsqueeze(0)),0) 
                    - c.unsqueeze(0)*(x+q.unsqueeze(0)))
            grad_d = torch.sum(grad_output * term, dim=0)
        
        # 计算c和q的梯度
        if ctx.needs_input_grad[3] or ctx.needs_input_grad[5]:
            common_term = grad_output * d.unsqueeze(0) * (2 * mask - 1)
            if ctx.needs_input_grad[3]:  # c
                grad_c = torch.sum(common_term * (x + q.unsqueeze(0)), dim=0)
            if ctx.needs_input_grad[5]:  # q
                grad_q = torch.sum(common_term * c.unsqueeze(0), dim=0)

        return grad_x, grad_p, grad_bias, grad_c, grad_d, grad_q

class AnalogReLULayer(nn.Module):
    def __init__(self, hidden_size, init_scale=0.9):
        super().__init__()
        self.hidden_size = hidden_size
        
        # 定义可学习参数向量
        self.p = nn.Parameter(torch.empty(hidden_size))
        self.bias = nn.Parameter(torch.empty(hidden_size))  # 更名为bias
        self.c = nn.Parameter(torch.empty(hidden_size))
        self.d = nn.Parameter(torch.empty(hidden_size))
        self.q = nn.Parameter(torch.empty(hidden_size))
        
        self.init_scale = init_scale
        self.reset_parameters()

    def reset_parameters(self):
        # 参数初始化策略
        nn.init.normal_(self.p, mean=1.0, std=0.1)
        nn.init.uniform_(self.bias, -self.init_scale, self.init_scale)
        nn.init.uniform_(self.q, -self.init_scale, self.init_scale)
        for param in [self.c, self.d, self.q]:
            nn.init.normal_(param, std=self.init_scale)
        
        # 确保参数稳定性
        with torch.no_grad():
            self.p.data.abs_()  # 保持p为正
            self.c.data.clamp_(-self.init_scale*2, self.init_scale*2)

    def forward(self, x):
        # 输入x形状: (batch_size, input_size)
        # 输出形状: (batch_size, hidden_size)
        assert x.dim() == 2, "Input must be 2D (batch, features)"
        return Analog_ReLU_Function.apply(
            x, 
            self.p,
            self.bias,
            self.c,
            self.d,
            self.q
        )

    def extra_repr(self):
        # 显示参数统计信息
        stats = []
        for name in ['p', 'bias', 'c', 'd', 'q']:
            param = getattr(self, name)
            stats.append(f"{name}: μ={param.mean().item():.2f} σ={param.std().item():.2f}")
        return "\n".join(stats)


# ============================== ReLK layer =================================
class ReLK_Function(Function):
    @staticmethod
    def forward(ctx, x, d1, d2, c):
       
        # 计算核心公式
        l = torch.clip(input=x, max=0)
        r = torch.clip(input=(-x), max=0)
        parelu_ = d1.unsqueeze(0)*l + d2.unsqueeze(0)*r + 1
        output = c.unsqueeze(0) * torch.clip(input=parelu_, min=0)

        # Save all needed tensors for backward
        ctx.save_for_backward(x, d1, d2, c, l, r, parelu_)
        
    
        return output

    @staticmethod
    def backward(ctx, grad_output):
        # Retrieve saved tensors from forward pass
        x, d1, d2, c, l, r, parelu_ = ctx.saved_tensors
        
        # Gradient of clip(parelu_, min=0)
        d_parelu = (parelu_ > 0).float() * grad_output * c.unsqueeze(0)
        
        # Gradient of c
        grad_c = torch.sum(grad_output * torch.clip(parelu_, min=0), dim=0)
        
        # Gradient of d1 and d2
        grad_d1 = torch.sum(d_parelu * l, dim=0)
        grad_d2 = torch.sum(d_parelu * r, dim=0)
        
        # Gradient of x
        dl_dx = (x < 0).float() * -1.0
        dr_dx = (x > 0).float()
        grad_x = d_parelu * (d1.unsqueeze(0) * dl_dx + d2.unsqueeze(0) * dr_dx)
        
        return grad_x, grad_d1, grad_d2, grad_c
    

class ReLK(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        
        # 定义可学习参数向量
        self.d1 = nn.Parameter(torch.empty(hidden_size))
        self.d2 = nn.Parameter(torch.empty(hidden_size))  # 更名为bias
        self.c = nn.Parameter(torch.empty(hidden_size))

        self.reset_parameters()

    def reset_parameters(self):
        # 参数初始化策略
        nn.init.ones_(self.d1)
        nn.init.ones_(self.d2)
        nn.init.ones_(self.c)

    def forward(self, x):
        # 输入x形状: (batch_size, input_size)
        # 输出形状: (batch_size, hidden_size)
        assert x.dim() == 2, "Input must be 2D (batch, features)"
        return ReLK_Function.apply(
            x, 
            self.d1,
            self.d2,
            self.c,
        )

"""
==================================================== 自定义模型 =========================================================
"""
# 自定义模型基本结构
class NormNet(nn.Module):
    # 初始化神经网络类, 需要参数(激活函数，隐藏层维度，是否使用batchnorm)
    def __init__(self, activation_func, layer_dim, input_dim=1, output_dim=1,  usebatchnorm=False, use_grad_norm=False, gamma=0, use_noise=False, random_act_prob=1):  
        
        super(NormNet, self).__init__()  # 继承父类的初始化
        
        # 初始化网络层
        self.__dim = layer_dim

        self.fc1 = CombinedLinear(input_dim, self.__dim, bias=1, use_grad_norm=use_grad_norm, gamma=gamma, use_noise=use_noise)  # 输入层到隐层的线性变换 (batch_size, 1)->(batch_size, dim)
        self.fc2 = CombinedLinear(self.__dim, self.__dim, bias=1, use_grad_norm=use_grad_norm, gamma=gamma, use_noise=use_noise) 
        self.fc3 = CombinedLinear(self.__dim, self.__dim, bias=1, use_grad_norm=use_grad_norm, gamma=gamma, use_noise=use_noise)
        self.fc4 = CombinedLinear(self.__dim, self.__dim, bias=1, use_grad_norm=use_grad_norm, gamma=gamma, use_noise=use_noise)
        self.fc5 = CombinedLinear(self.__dim, output_dim, bias=1, use_grad_norm=False, gamma=gamma, use_noise=use_noise)
        # self.output_layer = CombinedLinear(self.__dim, 1, bias=1, use_grad_norm=False, use_combination=use_combination)  # (batch_size, dim)->(batch_size, 1)

        self.batchnorm1 = nn.BatchNorm1d(
            num_features=self.__dim,
            eps=1e-10,  # 为避免除以零的一个小值
            momentum=0.5,  # 运行时统计量的动量
            affine=True,  # 是否使用可学习的仿射参数（gamma 和 beta）
            track_running_stats=True  # 是否跟踪运行时统计量
        )
        self.batchnorm2 = nn.BatchNorm1d(
            num_features=self.__dim,
            eps=1e-10,
            momentum=0.5,
            affine=True,
            track_running_stats=True
        )
          # 添加 BatchNorm1d 层

        self.batchnorm3 = nn.BatchNorm1d(
            num_features=self.__dim,
            eps=1e-10,
            momentum=0.5,
            affine=True,
            track_running_stats=True
        )

        self.batchnorm4 = nn.BatchNorm1d(
            num_features=self.__dim,
            eps=1e-10,
            momentum=0.5,
            affine=True,
            track_running_stats=True
        )

        self.usebatchnorm = usebatchnorm
        self.random_act_prob = random_act_prob
        self.activation_func = activation_func
        
    # 前向传播过程
    def forward(self, x):

        random_numbers = torch.rand(4) - self.random_act_prob
        do_combinations = torch.where(random_numbers < 0)[0]

        a1 = self.fc1(x, do_combination=False)
        o1 = self.activation_func(a1)
        if self.usebatchnorm == True:
            o1 = self.batchnorm1(o1)  # 应用 BatchNorm1d 层

        
        a2 = self.fc2(o1, prev_layer_info=(x, a1, self.activation_func), do_combination=(torch.tensor(0) in do_combinations))
        o2 = self.activation_func(a2)
        if self.usebatchnorm == True:
            o2 = self.batchnorm2(o2)  # 应用 BatchNorm1d 层

        a3 = self.fc3(o2, prev_layer_info=(o1, a2, self.activation_func), do_combination=(torch.tensor(1) in do_combinations))
        o3 = self.activation_func(a3)
        if self.usebatchnorm == True:
            o3 = self.batchnorm3(o3)  # 应用 BatchNorm1d 层

        a4 = self.fc4(o3, prev_layer_info=(o2, a3, self.activation_func), do_combination=(torch.tensor(2) in do_combinations))
        o4 = self.activation_func(a4)
        if self.usebatchnorm == True:
            o4 = self.batchnorm4(o4)  # 应用 BatchNorm1d 层

        a5 = self.fc5(o4, prev_layer_info=(o3, a4, self.activation_func), do_combination=(torch.tensor(3) in do_combinations))
        
        return a5

    #用于初始化神经网络权重和偏置
    def reset_parameters(self):
        # 手动设置fc1的权重和偏置
        if self.activation_func._get_name() == "CustomHardtanhLayer":
            std = 2
        else:
            std = 0.5
        # nn.init.normal_(self.fc1.weight, mean=0, std=std)  # 初始化
        # nn.init.normal_(self.fc2.weight, mean=0, std=std)
        # nn.init.normal_(self.fc3.weight, mean=0, std=std)
        # nn.init.normal_(self.fc4.weight, mean=0, std=std)
        # nn.init.normal_(self.output_layer.weight, mean=0, std=0.1)  # Xavier初始化

        nn.init.uniform_(self.fc1.weight, a=-std, b=std)
        nn.init.uniform_(self.fc2.weight, a=-std, b=std)
        nn.init.uniform_(self.fc3.weight, a=-std, b=std)
        nn.init.uniform_(self.fc4.weight, a=-std, b=std)


    # 用于在验证集上测试模型，并输出loss，要求按照“标准格式”的训练集作为参数
    def validation(self, val_set, criterion):
        self.eval()
        input = val_set[0]
        output = self.forward(input)
        target = val_set[1]
        loss = criterion(output, target)
    
        return loss
    
    # 单次训练函数，要求输入：标准格式训练集，取数据范围，评价函数，优化器，将会返回一个损失
    def single_train_iter(self, data_set, batch_range, criterion, optimizer):
        self.train()  # 设置模型为训练模式

        inputs = data_set[0][batch_range]
        targets = data_set[1][batch_range]
        # 前向传播
        outputs = self.forward(inputs)
        # 计算误差函数
        loss = criterion(outputs, targets)

        # 重置梯度
        for item in optimizer:
            item.zero_grad()
        
        # 反向传播计算梯度
        loss.backward()

        # 使用优化器进行优化
        for item in optimizer:
            item.step()
        
        return loss.detach()


"""
模型训练部分
"""
# 训练循环，需要参数：模型、数据集、验证集、评估函数、优化器、学习率更新器、迭代次数、batch_size, 输出循环书数
# 将会返回：模型，验证损失数组、error矩阵
def train_normalnet(model, data_set, val_set, criterion, optimizer, scheduler=None, batch_size=100, num_epochs=1000, show_epoch=20, print_info=True, plot_picture=True):
    
    # # 初始化
    # model.reset_parameters()

    # 确保opt装在列表里
    if type(optimizer) != list:
        optimizer = [optimizer]
        
    # 加入初始的loss
    initial_loss = model.validation(val_set, criterion).detach().numpy()
    losses = [initial_loss]
    val_losses = [initial_loss]

    for epoch in range(num_epochs):

        model.train()  # 设置模型为训练模式
        num_datas = len(data_set[0])

        # 在一个batch上进行训练 - 在这里可以按照顺序遍历，也可以使用随机的100个索引
        # batch_range = torch.arange(epoch*batch_size, (epoch+1)*batch_size) % num_datas
        batch_range = torch.randint(0, num_datas, (batch_size,))
        running_loss = model.single_train_iter(data_set, batch_range, criterion, optimizer)

        if scheduler:
            scheduler.step()  # 更新学习率
        
        
        if (epoch + 1) % (num_epochs//show_epoch) == 0:  # 如果是输出循环，则输出信息并保留训练信息
            # 保存训练集上的损失
            losses.append(running_loss.item())
            # 保存验证集上的损失
            val_loss = model.validation(val_set, criterion).item()
            val_losses.append(val_loss)
    
            # 输出一次信息
            if print_info:
                print(f'Epoch {epoch+1}/{num_epochs}, Loss: {running_loss}, Val_Loss: {val_loss}')
              
    model.eval()

    # ==================== 可视化优化 ==================== 
    if plot_picture:
        plt.figure(figsize=(10, 6))
        
        # 绘制双对数坐标曲线
        plt.semilogy(losses, label='Training Loss', alpha=0.8, linewidth=2)
        plt.semilogy(val_losses, label='Validation Loss', alpha=0.8, linestyle='--')
        
        # 增强可视化效果
        plt.title('Training Progress (Logarithmic Scale)')
        plt.xlabel('Epoch (Log Scale)')
        plt.ylabel('Loss (Log Scale)')
        plt.grid(True, which="both", ls="--", alpha=0.5)
        
        # 添加刻度辅助线
        plt.minorticks_on()
        plt.legend(frameon=True, fontsize=12)
        
        # 自动调整坐标轴范围
        plt.ylim(top=max(losses+val_losses)*1.1, 
                bottom=min(losses+val_losses)*0.9)
        
        plt.tight_layout()
        plt.show()
        
    if print_info:
        print('Finished Training')
    return model, val_losses


"""
以下是自定义优化方法
"""
# 自定义adam
class CustomOpt(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super(CustomOpt, self).__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                # 获取梯度
                grad = p.grad.data

                # 获取状态
                state = self.state[p]

                # 初始化状态
                if len(state) == 0:
                    state['step'] = 0
                    state['m'] = torch.zeros_like(p.data)  # 一阶矩
                    state['v'] = torch.zeros_like(p.data)  # 二阶矩

                # 从状态中读取值
                m, v = state['m'], state['v']
                beta1, beta2 = group['betas']

                # 更新步数
                state['step'] += 1

                # 更新一阶矩和二阶矩
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # 偏差修正
                m_hat = m / (1 - beta1 ** state['step'])
                v_hat = v / (1 - beta2 ** state['step'])

                # 更新参数
                p.data.addcdiv_(m_hat, v_hat.sqrt() + group['eps'], value=-group['lr'])

        return loss
    

# 带有梯度截断的随机梯度下降
class CustomSGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0, weight_decay=0, clip_value=None, multi_lr = 1.0):
        """
        自定义 SGD 优化器，支持动量、权重衰减和梯度裁剪。

        参数:
        - params: 需要优化的参数（通常是 model.parameters()）。
        - lr: 学习率（默认 0.01）。
        - momentum: 动量系数（默认 0）。
        - weight_decay: 权重衰减系数（L2 正则化，默认 0）。
        - clip_value: 梯度裁剪的阈值（默认 None，表示不裁剪）。
        """
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, clip_value=clip_value)
        super(CustomSGD, self).__init__(params, defaults)

    def step(self, closure=None):
        """
        执行一次参数更新。
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            # 获取超参数
            lr = group['lr']
            momentum = group['momentum']
            weight_decay = group['weight_decay']
            clip_value = group['clip_value']

            for p in group['params']:
                if p.grad is None:
                    continue

                # 获取梯度
                grad = p.grad.data

                # 梯度裁剪
                if clip_value is not None:
                    torch.nn.utils.clip_grad_norm_(p, clip_value)

                # 权重衰减（L2 正则化）
                if weight_decay != 0:
                    grad.add_(p.data, alpha=weight_decay)

                # 动量更新
                if momentum != 0:
                    param_state = self.state[p]  # 获取参数的状态
                    if 'momentum_buffer' not in param_state:
                        # 初始化动量缓冲区
                        buf = param_state['momentum_buffer'] = torch.clone(grad).detach()
                    else:
                        buf = param_state['momentum_buffer']
                        buf.mul_(momentum).add_(grad)  # 更新动量缓冲区
                    grad = buf  # 使用动量更新梯度

                # 更新参数
                p.data.add_(grad, alpha=-lr)

        return loss
    def reset_momentum(self):
        """重置所有参数的动量缓冲区（设置为None或零张量）"""
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                param_state = self.state[p]
                if 'momentum_buffer' in param_state:
                    # 方法1：完全删除动量缓冲区（下次step()时会重新初始化）
                    del param_state['momentum_buffer']
                    # 或 方法2：重置为零张量（保持相同设备/形状）
                    # param_state['momentum_buffer'].zero_()



"""
定义激活函数并封装
"""
# ===================== Custom Hardtanh =====================
# 将自定义激活函数封装为 PyTorch 函数
# 将自定义激活函数封装为 PyTorch 函数
class CustomHardtanhFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, beta):
        ctx.save_for_backward(x)  # 保存输入以供反向传播使用
        ctx.beta = beta  # 保存超参数 β
        return torch.clamp(x, min=-1, max=1)  # 使用 clamp 实现 Hardtanh

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors  # 获取保存的输入
        beta = ctx.beta  # 获取超参数 β

        # 默认梯度规则
        grad_input = grad_output.clone()

        # 检查是否需要衰减梯度
        output = torch.clamp(x, min=-1, max=1)  # 计算前向传播的输出
        mask = (output == - torch.sign(grad_output))  # 判断是否满足条件
        grad_input[mask] *= beta  # 衰减梯度

        return grad_input, None  # 返回输入的梯度和 None（因为 beta 不需要梯度）

# 封装为模块
class CustomHardtanhLayer(nn.Module):
    def __init__(self, beta=0.1):
        super(CustomHardtanhLayer, self).__init__()
        self.beta = beta

    def forward(self, x):
        return CustomHardtanhFunction.apply(x, self.beta)

# ===================== Custom ReLU =====================
class CustomReLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        """前向传播: max(0, x)"""
        ctx.save_for_backward(x)  # 保存输入用于反向传播
        return torch.clamp(x, min=0)  # ReLU等效于clamp(x, min=0)

    @staticmethod
    def backward(ctx, grad_output):
        """反向传播：梯度 = grad_output * (x > 0)"""
        x, = ctx.saved_tensors
        return grad_output * (x > 0).float()

class Custom_ReLU(nn.Module):
    def __init__(self):
        super().__init__()  # 必须调用父类初始化

    def forward(self, x):
        return CustomReLUFunction.apply(x)

# ===================== Custom SoftPlus =====================
import torch

class CustomSoftPlusFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, beta):
        """
        数值稳定的前向传播
        公式：f(x) = log(1 + exp(beta*x)) / beta
        """
        beta_x = beta * x
        
        # 分段处理避免数值溢出
        mask_large = beta_x > 20  # exp(beta_x) 会溢出，近似为 x
        mask_small = beta_x < -20  # exp(beta_x)趋近0，近似为0
        mask_mid = ~(mask_large | mask_small)
        
        # 计算中间区域
        beta_x_mid = beta_x[mask_mid]
        exp_beta_x = torch.exp(beta_x_mid)
        y_mid = torch.log(1 + exp_beta_x) / beta
        
        # 合并结果
        y = torch.empty_like(x)
        y[mask_large] = x[mask_large]  # log(exp(beta*x))/beta = beta*x/beta = x
        y[mask_small] = 0.0  # log(1+0)/beta = 0
        y[mask_mid] = y_mid
        
        # 保存中间变量用于反向传播
        ctx.save_for_backward(x, beta, mask_large, mask_small, mask_mid)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        """
        数值稳定的反向传播
        返回：对x的梯度, 对beta的梯度
        """
        x, beta, mask_large, mask_small, mask_mid = ctx.saved_tensors
        
        # 初始化梯度张量
        grad_x = torch.zeros_like(x)
        grad_beta = torch.zeros_like(beta)
        
        # ----------------- 对x的梯度 -----------------
        # 大值区域梯度为1
        grad_x[mask_large] = grad_output[mask_large]
        
        # 小值区域梯度为0
        grad_x[mask_small] = 0.0
        
        # 中间区域精确计算
        if mask_mid.any():
            beta_x_mid = beta * x[mask_mid]
            exp_beta_x = torch.exp(beta_x_mid)
            sigmoid = exp_beta_x / (1 + exp_beta_x)
            grad_x[mask_mid] = grad_output[mask_mid] * sigmoid
        
        # ----------------- 对beta的梯度 -----------------
        if ctx.needs_input_grad[1]:  # 仅当beta需要梯度时计算
            # 大值区域：df/dbeta ≈ (x*beta*x - log(exp(beta*x)))/beta² = (x² - x)/beta
            if mask_large.any():
                x_large = x[mask_large]
                term = (x_large**2 - x_large) / beta**2
                grad_beta += (grad_output[mask_large] * term).sum()
            
            # 中间区域精确计算
            if mask_mid.any():
                x_mid = x[mask_mid]
                beta_x_mid = beta * x_mid
                exp_beta_x = torch.exp(beta_x_mid)
                
                term1 = x_mid * exp_beta_x / (1 + exp_beta_x)
                term2 = torch.log(1 + exp_beta_x) / beta**2
                grad_beta_mid = (term1 - term2) * grad_output[mask_mid]
                grad_beta += grad_beta_mid.sum()
        
        return grad_x, grad_beta

class Custom_SoftPlus(nn.Module):
    def __init__(self, beta=1.0, trainable=False):
        super().__init__()
        self.trainable = trainable
        
        if trainable:
            self.beta = nn.Parameter(torch.tensor(float(beta)))
        else:
            self.register_buffer('beta', torch.tensor(float(beta)))

    def forward(self, x):
        # 将 beta 作为参数传入 Function
        return CustomSoftPlusFunction.apply(x, self.beta)

    def extra_repr(self):
        return f'beta={self.beta.item():.2f}, trainable={self.trainable}'
    



class SmolinNet(nn.Module):
    def __init__(self, hidden_size, input_weights, bias_range, activation_func, use_grad_norm, use_combination, gamma, input_train=False, device='cpu'):
        """
        hidden_size: 隐藏层神经元数量
        input_weights: 输入权重的一维Tensor (长度需等于hidden_size)
        bias_range: 偏置的分布区间[a, b]
        activation_func: 激活函数
        device: 设备 ('cpu' 或 'cuda')
        """
        super().__init__()
        assert len(input_weights) == hidden_size, "输入权重长度必须等于隐藏层大小"
        
        self.__dim = hidden_size
        self.hidden_size = hidden_size
        self.activation_func = activation_func
        self.device = device  # 存储设备信息
        
        # 初始化固定参数
        self.hidden_input_weights = nn.Parameter(input_weights.view(1, -1).to(device), requires_grad=input_train)
        sorted_biases = torch.rand(hidden_size, device=device)  # 生成[0,1)均匀分布随机数
        sorted_biases, _ = torch.sort(sorted_biases)            # 升序排列
        sorted_biases = sorted_biases * (bias_range[1] - bias_range[0]) + bias_range[0]  # 缩放至目标范围
        self.mesh = nn.Parameter(
            torch.rand(hidden_size, device=device)*(bias_range[1] - bias_range[0]) - (bias_range[1] - bias_range[0])/2,  # 初始化均匀分布
            requires_grad=False  # 禁用自动梯度
        )
        self.hidden_bias = nn.Parameter((- self.mesh * self.hidden_input_weights.detach()), requires_grad=False)
        
        # 可训练的输出层
        self.output_layer = CombinedLinear(self.__dim, 1, bias=1, use_grad_norm=use_grad_norm, use_combination=use_combination, gamma=gamma, use_noise=False).to(device)
        self._init_output_weights()
        
        # 训练历史记录
        self.history = []
        self.param_history = []

    def _init_output_weights(self):
        """初始化输出层权重"""
        nn.init.normal_(self.output_layer.weight)

    def forward(self, x, canning=False):
        # 输入维度检查
        if x.dim() != 2:
            raise ValueError(f"输入应为二维Tensor (batch_size, 1)，当前维度: {x.dim()}")

        # 隐藏层计算
        a1 = x * self.hidden_input_weights + self.hidden_bias
        o1 = self.activation_func(a1)
        
        # 输出层计算
        output = self.output_layer(o1)
        
        # 记录前向传播过程
        if canning:
            self.history.append({
                "x": x.detach(),
                "hidden_input": a1.detach(),
                "hidden_output": o1.detach(),
                "output": output.detach()
            })
        return output
    
    # 寻找最近的一个中心
    def find_near(self, x):  # 注意这里传入是一个数字float！
        mesh = self.mesh
        mesh.to("cpu")
        x_ = torch.tensor(x, "cpu")  # 转换为张量并移动到设备

        # 查找插入位置（右边界）
        i = torch.searchsorted(mesh, x_, side='right')
        
        # 处理边界条件
        i_left = torch.clamp(i - 1, 0)
        i_right = torch.clamp(i, max=len(mesh)-1)
        
        # 计算双侧距离
        signed_dist_left = x_ - mesh[i_left]
        signed_dist_right = x_ - mesh[i_right]
        dist_left = torch.abs(signed_dist_left)
        dist_right = torch.abs(signed_dist_right)
        
        left = dist_left < dist_right
        # 确定最近索引
        nearest_idx = torch.where(left, i_left, i_right)
        # 计算最小距离
        min_dist = torch.where(left, signed_dist_left, signed_dist_right)

        return (
            nearest_idx,  # 索引
            min_dist       # 距离
        )
    
    # 寻找在搜索半径之内的几个中心
    def find_nears(self, x, r):  

        mesh = self.mesh
        mesh.to("cpu")
        x_ = torch.tensor(x, device="cpu")  # 转换为张量并移动到设备

        # 查找插入位置（右边界）
        i = torch.searchsorted(mesh, x_, side='right')
        
        # 处理边界条件
        max = self.hidden_size - 1
        i_left = torch.clamp(i - 1, 0)
        i_right = torch.clamp(i, max=max)
        
        # 计算双侧距离
        signed_dist_left = x_ - mesh[i_left]
        signed_dist_right = x_ - mesh[i_right]
        dist_left = torch.abs(signed_dist_left)
        dist_right = torch.abs(signed_dist_right)
        
        left = dist_left < dist_right
        # 确定最近索引
        seedindex = torch.where(left, i_left, i_right)
        # 计算最小距离
        min_dist = torch.where(left, signed_dist_left, signed_dist_right)

        indexes = [seedindex]
        min_dists = [min_dist]

                   
        if torch.abs(min_dist) < r:
            j = 1 if left else 0
            while 1:
                index_nighbor = i_left - j
                if index_nighbor >= 0:
                    nighbor = mesh[index_nighbor]
                    signed_dist_nighbor = x_ - nighbor
                    dist_nighbor = torch.abs(signed_dist_nighbor)
                    j += 1
                    if dist_nighbor > r:
                        break
                    else:
                        indexes.append(index_nighbor)
                        min_dists.append(signed_dist_nighbor)
                else:
                    break

            j = 0 if left else 1
            while 1:
                index_nighbor = i_right + j
                if index_nighbor <= max:
                    nighbor = mesh[index_nighbor]
                    signed_dist_nighbor = x_ - nighbor
                    dist_nighbor = torch.abs(signed_dist_nighbor)
                    j += 1
                    if dist_nighbor > r:
                        break
                    else:
                        indexes.append(index_nighbor)
                        min_dists.append(signed_dist_nighbor)
                else:
                    break


        return(indexes, min_dists)
        
    
    def collect_parameters(self):
        """收集当前网络参数"""
        params = {
            "input_weights": self.hidden_input_weights.detach().clone(),
            "hidden_bias": self.hidden_bias.detach().clone(),
            "output_weights": self.output_layer.weight.detach().clone(),
        }
        self.param_history.append(params)

    def reset_parameters(self):
        """重置可训练参数"""
        self._init_output_weights()

    def initialize_history(self):
        """清空历史记录"""
        self.history = []
        self.param_history = []

    def validation(self, val_set, criterion):
        self.eval()
        self.initialize_history()
        input = val_set[0]
        output = self.forward(input)
        target = val_set[1]
        loss = criterion(output, target)

        return loss

    def visualize_activations(self, val_set, new_can=True):
        """可视化激活值"""
        if new_can:
            _ = self.forward(val_set[0], True)
        else:
            if len(self.history)==0:
                print("No valuable history")
                return  

        last_batch = self.history[-1]
        x_vals = last_batch["x"].squeeze().cpu().numpy()
        
        plt.figure(figsize=(20, 20))
        
        # 绘制隐藏层输入
        plt.subplot(2, 2, 1)
        for i in range(self.__dim):
            plt.plot(x_vals, last_batch["hidden_input"][:, i].cpu().numpy(), label=f"Neuron {i}")
        plt.title("Hidden Layer Inputs")
        
        # 绘制隐藏层输出
        plt.subplot(2, 2, 2)
        for i in range(self.__dim):
            plt.plot(x_vals, last_batch["hidden_output"][:, i].cpu().numpy())
        plt.title("Hidden Layer Outputs")
        
        # 绘制最终输出
        plt.subplot(2, 2, 3)
        plt.plot(x_vals, last_batch["output"].cpu().numpy(), label="Network Output")
        plt.plot(val_set[0].cpu().numpy(), val_set[1].cpu().numpy(), label="Ground Truth")
        plt.title("Final Output")

        # 绘制误差输出
        plt.subplot(2, 2, 4)
        plt.plot(x_vals, torch.abs(last_batch["output"].cpu() - val_set[1].cpu()).numpy(), label="Output error")
        plt.title("Final error")
        
        plt.tight_layout()
        plt.legend()
        plt.show()


def smooth_decay(t, mid):
    """
    平滑下降函数(输入需要是1-0范围)
    """
    t = torch.tensor((t-mid/2)/(mid/10))
    return (torch.exp(-t)/(torch.exp(-t)+1)).item()


def train_SmolinNet(model, train_set, val_set, criterion, optimizer, scheduler=None, beta=0.01, mapping_interval=100,
                   num_epochs=1000, batch_size=100, show_interval=100, 
                   verbose=True, picture_show=True, mapping_trining=True, device='cpu'):
    train_losses = []
    val_losses = []
    move = [[] for _ in range(model.hidden_size)]
    cs = []
    val_inputs, val_targets = val_set

    # 将数据移动到设备
    val_inputs = val_inputs.to(device)
    val_targets = val_targets.to(device)

    # 初始验证
    model.eval()
    with torch.no_grad():
        val_pred = model(val_inputs)
        val_loss = criterion(val_pred, val_targets)
        val_losses.append(torch.log(val_loss).item())
        train_losses.append(torch.log(val_loss).item())
    
    for epoch in range(num_epochs):
        model.train()
        if not mapping_trining or epoch >= num_epochs/3:
            model.hidden_bias.requires_grad = True
        else:
            model.hidden_bias.requires_grad = False

        # 随机选择训练批次
        indices = torch.randint(0, len(train_set[0]), (batch_size,))
        inputs = train_set[0][indices].to(device)
        targets = train_set[1][indices].to(device)
        
        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        # print(model.activation_func.c.grad)
        # print(model.activation_func.c)
        if hasattr(model.activation_func, 'c'):
            cs.append(model.activation_func.c.item())
        
        # 记录训练损失
        train_losses.append(torch.log(loss).item())

        if mapping_trining and epoch < num_epochs/3:
            model.hidden_bias.data = (- model.mesh * model.hidden_input_weights.detach().clone())  

            if epoch % mapping_interval == 0:
                # 偏置调整步骤（关键新增逻辑）
                model.eval()
                with torch.no_grad():
                    # 准备验证数据
                    
                    # 采样验证数据
                    # sample_size = max(1, len(val_inputs))
                    # sample_idx = torch.randperm(len(val_inputs))[:sample_size]
                    # sample_inputs = val_inputs[sample_idx] 
                    # sample_outputs = sample_inputs

                    sample_size = int(100 * model.hidden_size)
                    sample_idx = torch.randint(low=0, high=len(train_set[0]), size=(sample_size,))
                    sample_inputs = train_set[0][sample_idx].to("cpu")
                    sample_outputs = train_set[1][sample_idx].to("cpu")

                    # sample_size = batch_size
                    # sample_inputs = inputs
                    # sample_outputs = targets
                                
                    # 计算样本损失
                    sample_outputs = model(sample_inputs)
                    sample_losses = torch.abs(sample_outputs - sample_inputs)

                    # 更新偏置参数
                    for k in range(sample_size):
                        # zeta = beta * smooth_decay(epoch, num_epochs//2)
                        zeta = beta
                        val_in = sample_inputs[k].item()
                        loss_val = sample_losses[k].item()

                        # 计算最近的编号和距离
                        # idx, distance = model.find_near(val_in)
                        idxs, distances = model.find_nears(val_in, r=2/model.hidden_size)
                        for idx, distance in zip(idxs, distances):
                            # 调出最近的那个位置的值
                            x_i = model.mesh[idx].detach().clone()
                            
                            # 计算调整
                            
                            
                            # delta = zeta * loss_val * torch.log(torch.abs(distance) + 1) * torch.sign(distance)
                            delta = zeta * torch.exp(torch.tensor(loss_val - loss.item())) * distance
                            # delta = zeta * loss_val * distance
                            new_x = x_i + delta
                            
                            # 判断调整条件
                            move_condition = (
                                (new_x < val_in and x_i < val_in) or 
                                (new_x > val_in and x_i > val_in)
                            )

                            # 应用更新
                            if move_condition:
                                model.mesh.data[idx] = new_x
                            else:
                                model.mesh.data[idx] = val_in
                                # print("bad move")

                            # 检查是否出现逆序！
                            mesh = model.mesh.detach().flatten()
                            diffs = torch.diff(mesh)
                            is_ordered = torch.all(diffs >= 0).item()
                            if not is_ordered:
                                print(mesh)
                                raise ValueError("❌ Mesh出现逆序!")
                        
                        
                        move[idx].append(mesh[idx].item())
                        
                    model.hidden_bias.data = (- model.mesh * model.hidden_input_weights.detach().clone())
                  
        # 定期验证
        if (epoch + 1) % show_interval == 0:
            model.eval()
            with torch.no_grad():
                val_pred = model(val_inputs)
                val_loss = criterion(val_pred, val_targets)
                val_losses.append(torch.log(val_loss).item())
                
            if verbose:
                print(f"Epoch [{epoch+1:04d}/{num_epochs}] | "
                      f"Train Loss: {loss.item():.8f} | "
                      f"Val Loss: {val_loss.item():.8f}")
    if picture_show:        
        # 绘制训练曲线
        plt.plot(train_losses, label="Training Loss(log)")
        plt.plot([i * show_interval for i in range(len(val_losses))], 
                val_losses, label="Validation Loss(log)")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.show()
    
    if hasattr(model.activation_func, 'c'):
        return model, train_losses, val_losses, move, cs
    else:
        return model, train_losses, val_losses, move
    

"""
===================================== 绘制训练图函数 =========================================
"""
def visualize_losses(run_losses, val_losses):
    plt.figure(figsize=(10, 6))

    # 绘制损失曲线（对数坐标）
    plt.semilogy(run_losses, label='Training Loss', 
                linewidth=2, alpha=0.8, color='royalblue')
    plt.semilogy(val_losses, label='Validation Loss', 
                linewidth=2, alpha=0.8, color='darkorange', linestyle='--')

    # 添加图表元素
    plt.title("Training vs Validation Loss (Log Scale)", fontsize=14, pad=20)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss (log scale)", fontsize=12)
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.legend(fontsize=12)

    # 优化坐标轴刻度
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.gca().yaxis.set_minor_formatter(plt.FormatStrFormatter("%.1e"))
    plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    # 显示图表
    plt.tight_layout()
    plt.show()



# =========== 写了一个自定义的schdlular =============
from torch.optim.lr_scheduler import LRScheduler
import math

def _warn_get_lr_called_within_step(lr_scheduler: LRScheduler):
    if not lr_scheduler._get_lr_called_within_step:
        warnings.warn(
            "To get the last learning rate computed by the scheduler, "
            "please use `get_last_lr()`.",
            UserWarning,
            stacklevel=2,
        )

class _enable_get_lr_call:
    def __init__(self, o: LRScheduler):
        self.o = o

    def __enter__(self):
        self.o._get_lr_called_within_step = True
        return self

    def __exit__(self, type, value, traceback):
        self.o._get_lr_called_within_step = False


class CosineAnnealingWarmRestarts(LRScheduler):
    r"""Set the learning rate of each parameter group using a cosine annealing schedule.

    The :math:`\eta_{max}` is set to the initial lr, :math:`T_{cur}`
    is the number of epochs since the last restart and :math:`T_{i}` is the number
    of epochs between two warm restarts in SGDR:

    .. math::
        \eta_t = \eta_{min} + \frac{1}{2}(\eta_{max} - \eta_{min})\left(1 +
        \cos\left(\frac{T_{cur}}{T_{i}}\pi\right)\right)

    When :math:`T_{cur}=T_{i}`, set :math:`\eta_t = \eta_{min}`.
    When :math:`T_{cur}=0` after restart, set :math:`\eta_t=\eta_{max}`.

    It has been proposed in
    `SGDR: Stochastic Gradient Descent with Warm Restarts`_.

    Args:
        optimizer (Optimizer): Wrapped optimizer.
        T_0 (int): Number of iterations until the first restart.
        T_mult (int, optional): A factor by which :math:`T_{i}` increases after a restart. Default: 1.
        eta_min (float, optional): Minimum learning rate. Default: 0.
        last_epoch (int, optional): The index of the last epoch. Default: -1.
        verbose (bool | str): If ``True``, prints a message to stdout for
            each update. Default: ``False``.

            .. deprecated:: 2.2
                ``verbose`` is deprecated. Please use ``get_last_lr()`` to access the
                learning rate.

    .. _SGDR\: Stochastic Gradient Descent with Warm Restarts:
        https://arxiv.org/abs/1608.03983
    """

    def __init__(
        self,
        optimizer: Optimizer,
        T_0: int,
        T_mult=1,
        eta_min=0.0,
        last_epoch=-1,
        verbose="deprecated",
        coefficient=0.8
    ):  # noqa: D107
        if T_0 <= 0 or not isinstance(T_0, int):
            raise ValueError(f"Expected positive integer T_0, but got {T_0}")
        if T_mult < 1 or not isinstance(T_mult, int):
            raise ValueError(f"Expected integer T_mult >= 1, but got {T_mult}")
        if not isinstance(eta_min, (float, int)):
            raise ValueError(
                f"Expected float or int eta_min, but got {eta_min} of type {type(eta_min)}"
            )
        self.T_0 = T_0
        self.T_i = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.T_cur = last_epoch
        self.coefficient=coefficient
        self.counter = 0
        super().__init__(optimizer, last_epoch, verbose)

    def get_lr(self):
        """Compute the initial learning rate."""
        _warn_get_lr_called_within_step(self)

        return [
            self.eta_min
            + (self.coefficient**self.counter) * (base_lr - self.eta_min)
            * (1 + math.cos(math.pi * self.T_cur / self.T_i))
            / 2
            for base_lr in self.base_lrs
        ]

    def step(self, epoch=None):
        """Step could be called after every batch update.

        Example:
            >>> # xdoctest: +SKIP("Undefined vars")
            >>> scheduler = CosineAnnealingWarmRestarts(optimizer, T_0, T_mult)
            >>> iters = len(dataloader)
            >>> for epoch in range(20):
            >>>     for i, sample in enumerate(dataloader):
            >>>         inputs, labels = sample['inputs'], sample['labels']
            >>>         optimizer.zero_grad()
            >>>         outputs = net(inputs)
            >>>         loss = criterion(outputs, labels)
            >>>         loss.backward()
            >>>         optimizer.step()
            >>>         scheduler.step(epoch + i / iters)

        This function can be called in an interleaved way.

        Example:
            >>> # xdoctest: +SKIP("Undefined vars")
            >>> scheduler = CosineAnnealingWarmRestarts(optimizer, T_0, T_mult)
            >>> for epoch in range(20):
            >>>     scheduler.step()
            >>> scheduler.step(26)
            >>> scheduler.step() # scheduler.step(27), instead of scheduler(20)
        """
        if epoch is None and self.last_epoch < 0:
            epoch = 0

        if epoch is None:
            epoch = self.last_epoch + 1
            self.T_cur = self.T_cur + 1
            if self.T_cur >= self.T_i:
                self.T_cur = self.T_cur - self.T_i
                self.T_i = self.T_i * self.T_mult
                self.counter += 1
        else:
            if epoch < 0:
                raise ValueError(f"Expected non-negative epoch, but got {epoch}")
            if epoch >= self.T_0:
                if self.T_mult == 1:
                    self.T_cur = epoch % self.T_0

                else:
                    n = int(
                        math.log(
                            (epoch / self.T_0 * (self.T_mult - 1) + 1), self.T_mult
                        )
                    )
                    self.T_cur = epoch - self.T_0 * (self.T_mult**n - 1) / (
                        self.T_mult - 1
                    )
                    self.T_i = self.T_0 * self.T_mult ** (n)
                    
            else:
                self.T_i = self.T_0
                self.T_cur = epoch
        self.last_epoch = math.floor(epoch)

        with _enable_get_lr_call(self):
            for i, data in enumerate(zip(self.optimizer.param_groups, self.get_lr())):
                param_group, lr = data
                param_group["lr"] = lr

        self._last_lr = [group["lr"] for group in self.optimizer.param_groups]