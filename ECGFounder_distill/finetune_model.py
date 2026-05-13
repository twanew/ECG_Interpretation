from torch import optim

from model.SHECGNet import SHECGNet
from model.net1d import Net1D

import torch.nn as nn
import torch

from model.resnet50 import ResNet, Bottleneck

def ft_12lead_SHECGNet_zero(device, pth, n_classes,criterion=None):
    model = SHECGNet(n_classes=n_classes)
    checkpoint = torch.load(pth, map_location=device)
    extra_target_layers = ["down_signal.weight","down_signal.bias"]
    # extra_target_layers = ["down_signal.weight","down_signal.bias",
    #                        "agent_signal_dense.weight","agent_signal_dense.bias"]
    filtered_state_dict = {
        layer_name: weight_tensor
        for layer_name, weight_tensor in checkpoint['state_dict'].items()
        if layer_name.startswith("signal") or layer_name in extra_target_layers # 只保留前缀为"signal"的层
    }
    # for layer_name in filtered_state_dict.keys():
    #     print(layer_name)
    model.load_state_dict(filtered_state_dict, strict=False)

    for layer_name, param in model.named_parameters():
        # 满足「以signal开头」或「在额外列表中」→ 冻结该层参数
        if layer_name.startswith("signal") or layer_name in extra_target_layers:
            param.requires_grad = False
        else:
            # 非目标层保持可训练（默认requires_grad=True，可省略此句，此处为清晰展示）
            param.requires_grad = True

    if criterion:
        optimizer = optim.Adam([
            {'params': model.parameters()},
            {'params': criterion.parameters()}
        ],lr=0.001)  # 可学习gamma的学习率（建议单独设置，略小于模型学习率）, lr=0.001, weight_decay=0.00001)
    else:
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.00001)
    model.to(device)

    # # 验证冻结效果
    # print("\n=== 参数冻结验证 ===")
    # for name, param in model.named_parameters():
    #     print(f"{name}: requires_grad = {param.requires_grad}")
    #
    # # 验证权重是否加载成功（对比参数值）
    # print("\n=== 权重加载验证 ===")
    # # 示例：检查first_conv的权重是否非初始值
    # pretrained_weight = state_dict['first_conv.conv.weight']
    # model_weight = model.signalFea.first_conv.conv.weight.data
    # print(f"first_conv权重是否匹配: {torch.allclose(pretrained_weight, model_weight)}")

    return model,optimizer

#冻结Net1D主干网络
def ft_12lead_SHECGNet(device, pth, n_classes, criterion=None,linear_prob=False):
    model = SHECGNet(n_classes=n_classes)

    checkpoint = torch.load(pth, map_location=device)
    state_dict = checkpoint['state_dict']
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith('dense.')}

    # 3. 加载权重到signalFea部分（处理key的前缀）
    # 构建新的state_dict，key加上'signalFea.'前缀以匹配完整模型
    model_state_dict = model.state_dict()
    new_state_dict = {}
    for k, v in state_dict.items():
        full_key = f'signalFea.{k}'  # 匹配SHECGNet中的signalFea子模块
        if full_key in model_state_dict:
            new_state_dict[full_key] = v
        else:
            print(f"警告：权重key {k} 未匹配到模型中的 {full_key}")

    # 4. 加载权重（strict=False允许只加载部分权重）
    model.load_state_dict(new_state_dict, strict=False)

    # 5. 冻结signalFea中加载的参数（除了dense层）
    for name, param in model.signalFea.named_parameters():
        if not name.startswith('dense'):  # 只冻结非dense层的参数
            param.requires_grad = False
            # print(f"冻结参数: signalFea.{name}")
        else:
            param.requires_grad = True  # 保持dense层可训练
            # print(f"保持可训练: signalFea.{name}")
    if criterion:
        optimizer = optim.Adam([
            {'params': model.parameters()},
            {'params': criterion.parameters()}
        ],lr=0.001)  # 可学习gamma的学习率（建议单独设置，略小于模型学习率）, lr=0.001, weight_decay=0.00001)
    else:
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.00001)
    model.to(device)

    # # 验证冻结效果
    # print("\n=== 参数冻结验证 ===")
    # for name, param in model.named_parameters():
    #     print(f"{name}: requires_grad = {param.requires_grad}")
    #
    # # 验证权重是否加载成功（对比参数值）
    # print("\n=== 权重加载验证 ===")
    # # 示例：检查first_conv的权重是否非初始值
    # pretrained_weight = state_dict['first_conv.conv.weight']
    # model_weight = model.signalFea.first_conv.conv.weight.data
    # print(f"first_conv权重是否匹配: {torch.allclose(pretrained_weight, model_weight)}")

    return model, optimizer

def ft_all_SHECGNet(device, pth, n_classes, linear_prob=False):
    model = SHECGNet(n_classes=n_classes)

    checkpoint = torch.load(pth, map_location=device)
    state_dict = checkpoint['state_dict']
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith('dense.')}

    # 3. 加载权重到signalFea部分（处理key的前缀）
    # 构建新的state_dict，key加上'signalFea.'前缀以匹配完整模型
    model_state_dict = model.state_dict()
    new_state_dict = {}
    for k, v in state_dict.items():
        full_key = f'signalFea.{k}'  # 匹配SHECGNet中的signalFea子模块
        if full_key in model_state_dict:
            new_state_dict[full_key] = v
        else:
            print(f"警告：权重key {k} 未匹配到模型中的 {full_key}")

    # 4. 加载权重（strict=False允许只加载部分权重）
    model.load_state_dict(new_state_dict, strict=False)

    # 第二步：将参数分组，为不同组设置不同学习率
    param_groups = []

    # 分组1：model.signalFea中非dense开头的参数，学习率=0.00001（1e-5）
    non_dense_params = [
        param for name, param in model.signalFea.named_parameters()
        if not name.startswith('dense') and param.requires_grad
    ]
    param_groups.append({
        'params': non_dense_params,
        'lr': 5e-5  # 非dense层学习率设为0.00001
    })

    # 分组2：model.signalFea中dense开头的参数，可自定义学习率（示例设为1e-4）
    dense_params = [
        param for name, param in model.signalFea.named_parameters()
        if name.startswith('dense') and param.requires_grad
    ]
    param_groups.append({
        'params': dense_params,
        'lr': 1e-3  # dense层学习率，可根据需求调整
    })

    # （可选）分组3：模型其他部分的参数（如果有），统一设置学习率
    other_params = [
        param for name, param in model.named_parameters()
        if 'signalFea' not in name and param.requires_grad
    ]
    param_groups.append({
        'params': other_params,
        'lr': 1e-3  # 模型其他部分学习率，可调整
    })

    # 第三步：构建优化器（以Adam为例，可替换为SGD、AdamW等）
    # 注意：这里不写全局lr，由各组的lr单独指定
    optimizer = optim.Adam(param_groups,weight_decay=0.00001)


    model.to(device)

    # # 验证冻结效果
    # print("\n=== 参数冻结验证 ===")
    # for name, param in model.named_parameters():
    #     print(f"{name}: requires_grad = {param.requires_grad}")
    #
    # # 验证权重是否加载成功（对比参数值）
    # print("\n=== 权重加载验证 ===")
    # # 示例：检查first_conv的权重是否非初始值
    # pretrained_weight = state_dict['first_conv.conv.weight']
    # model_weight = model.signalFea.first_conv.conv.weight.data
    # print(f"first_conv权重是否匹配: {torch.allclose(pretrained_weight, model_weight)}")

    return model,optimizer

#教师模型学习率为1e-4,学生学习率为1e-3
def ft_st_SHECGNet(device, pth, n_classes, linear_prob=False):
    model = SHECGNet(n_classes=n_classes)

    checkpoint = torch.load(pth, map_location=device)
    state_dict = checkpoint['state_dict']
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith('dense.')}

    # 3. 加载权重到signalFea部分（处理key的前缀）
    # 构建新的state_dict，key加上'signalFea.'前缀以匹配完整模型
    model_state_dict = model.state_dict()
    new_state_dict = {}
    for k, v in state_dict.items():
        full_key = f'signalFea.{k}'  # 匹配SHECGNet中的signalFea子模块
        if full_key in model_state_dict:
            new_state_dict[full_key] = v
        else:
            print(f"警告：权重key {k} 未匹配到模型中的 {full_key}")

    # 4. 加载权重（strict=False允许只加载部分权重）
    model.load_state_dict(new_state_dict, strict=False)
    # 5. 冻结signalFea中加载的参数（除了dense层）
    for name, param in model.signalFea.named_parameters():
        if not name.startswith('dense'):  # 只冻结非dense层的参数
            param.requires_grad = False
            # print(f"冻结参数: signalFea.{name}")
        else:
            param.requires_grad = True  # 保持dense层可训练

    # 第二步：将参数分组，为不同组设置不同学习率
    params_signal_cross = []  # 存储signal/cross前缀的参数
    params_image = []  # 存储image前缀的参数

    # 遍历模型所有命名参数，按前缀分类
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.requires_grad:  # 只处理需要梯度更新的参数
                if name.startswith(("signal", "cross","dense")):
                    params_signal_cross.append(param)
                elif name.startswith(("image","imageFea")):
                    params_image.append(param)

    # 构建参数组（优化器需要接收参数组列表）
    param_groups = [
        {"params": params_signal_cross, "lr": 0.0001},
        {"params": params_image, "lr": 0.001}
    ]

    # 4. 构建优化器（以Adam为例，可替换为SGD/AdamW等）
    optimizer = optim.Adam(
        param_groups,
        weight_decay=1e-4  # 可选：添加权重衰减防止过拟合
    )

    model.to(device)

    # 5. 核心功能：逐参数打印学习率（重点修改部分）
    # print("\n=== 每层网络的学习率详情 ===")
    # # 先打印可训练参数的学习率（从优化器参数组中匹配）
    # trained_param_names = []  # 记录已打印的可训练参数名，避免重复
    # for group in optimizer.param_groups:
    #     group_lr = group["lr"]
    #     for param in group["params"]:
    #         param_name = param_to_name[param]
    #         trained_param_names.append(param_name)
    #         print(f"参数 {param_name} → 学习率：{group_lr}")
    #
    # # 再打印冻结参数的学习率（标注为无）
    # print("\n=== 冻结参数的学习率详情 ===")
    # for name, param in model.named_parameters():
    #     if name.startswith("signalFea"):
    #         print(f"参数 {name} → 学习率：冻结（无）")
    #
    # # 可选：验证是否所有参数都被覆盖（防止遗漏）
    # all_param_names = [name for name, _ in model.named_parameters()]
    # unprinted_names = [name for name in all_param_names if
    #                    name not in trained_param_names and not name.startswith("signalFea")]
    # if unprinted_names:
    #     print(f"\n=== 注意：以下参数未设置学习率 ===")
    #     for name in unprinted_names:
    #         print(f"参数 {name} → 学习率：未指定（可能无前缀）")

    return model,optimizer

def ft_12lead_imageNet_zero(device, n_classes,criterion=None):
    model = SHECGNet(n_classes=n_classes)
    if criterion:
        optimizer = optim.Adam([
            {'params': model.parameters()},
            {'params': criterion.parameters()}
        ],lr=0.001)  # 可学习gamma的学习率（建议单独设置，略小于模型学习率）, lr=0.001, weight_decay=0.00001)
    else:
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.00001)
    model.to(device)
    return model,optimizer

def ft_12lead_ECGFounder(device, pth, n_classes,criterion=None):
    model = SHECGNet(n_classes=n_classes)
    checkpoint = torch.load(pth, map_location=device)
    state_dict = checkpoint['state_dict']
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith('dense.')}
    model.signalFea.load_state_dict(state_dict, strict=True)

    for layer_name, param in model.signalFea.named_parameters():
        param.requires_grad = False

    if criterion:
        optimizer = optim.Adam([
            {'params': model.parameters()},
            {'params': criterion.parameters()}
        ],lr=0.001)  # 可学习gamma的学习率（建议单独设置，略小于模型学习率）, lr=0.001, weight_decay=0.00001)
    else:
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.00001)
    model.to(device)

    return model,optimizer