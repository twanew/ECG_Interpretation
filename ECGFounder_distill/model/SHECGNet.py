import torch
import torch.nn as nn
from einops import rearrange
from timm.layers import DropPath, to_2tuple, trunc_normal_

from model.densenet import DenseNet
from model.efficientNet import EffNetV2
from model.resnet50 import ResNet, Bottleneck, BasicBlock
from model.net1d import Net1D

class Mlp(nn.Module):

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.ReLU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 qkv_bias=False,
                 qk_scale=None,
                 attn_drop=0.,
                 proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, query, key=None, *, value=None, mask=None):

        B, N, C = query.shape
        if key is None:
            key = query
        if value is None:
            value = key
        S = key.size(1)
        # [B, nh, N, C//nh]
        q = rearrange(self.q_proj(query), 'b n (h c)-> b h n c', h=self.num_heads, b=B, n=N, c=C // self.num_heads)
        # [B, nh, S, C//nh]
        k = rearrange(self.k_proj(key), 'b n (h c)-> b h n c', h=self.num_heads, b=B, c=C // self.num_heads)
        # [B, nh, S, C//nh]
        v = rearrange(self.v_proj(value), 'b n (h c)-> b h n c', h=self.num_heads, b=B, c=C // self.num_heads)

        # [B, nh, N, S]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        distill_attn = attn
        attn = self.attn_drop(attn)
        assert attn.shape == (B, self.num_heads, N, S)

        # [B, nh, N, C//nh] -> [B, N, C]
        # out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = rearrange(attn @ v, 'b h n c -> b n (h c)', h=self.num_heads, b=B, n=N, c=C // self.num_heads)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out, distill_attn

class CrossAttnBlock(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 is_tanh=False,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm,
                 post_norm=False): #选用前置归一化，让交叉注意力聚焦于特征的语义关联，而非 “哪个分支的数值更大”
        super().__init__()
        self.is_tanh = is_tanh
        if post_norm:
            self.norm_post = norm_layer(dim)
            self.norm_q = nn.Identity()
            self.norm_k = nn.Identity()
        else:
            self.norm_q = norm_layer(dim)
            self.norm_k = norm_layer(dim)
            self.norm_post = nn.Identity()
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.gate_attn = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.gate_dense = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
    def forward(self, query, key, *, mask=None):
        x = query
        attn_v,dis_attn = self.attn(self.norm_q(query), self.norm_k(key), mask=mask)
        if self.is_tanh:
            x = x + torch.tanh(self.gate_attn)*self.drop_path(attn_v)
            x = x + torch.tanh(self.gate_dense)*self.drop_path(self.mlp(self.norm2(x)))
        else:
            x = x + self.drop_path(attn_v)
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        x = self.norm_post(x)
        return x, dis_attn

def choose_chan(channel_weight,agent_fea,channel_num=512,rate=1.0):
    batch = channel_weight.shape[0]
    top_70_percent = int(channel_num * rate)  # 保留的通道数：358
    sorted_weights, sorted_indices = torch.sort(channel_weight, dim=1, descending=True)
    top_indices = sorted_indices[:, :top_70_percent]  # 形状：[32, 358]
    mask = torch.zeros_like(channel_weight, dtype=torch.float32)  # 形状[32, 512]
    batch_indices = torch.arange(batch).unsqueeze(1)  # 形状[32, 1]，对应每个样本
    mask[batch_indices, top_indices] = 1.0
    mask = mask.unsqueeze(2)  # 形状从[32, 512] → [32, 512, 1]，可自动广播到[32, 512, 32]
    agent_fea_filtered = agent_fea * mask
    return agent_fea_filtered

class SEAttn(nn.Module):

    def __init__(self,
                 r=4,
                 out_channels=512,
                 is_tanh=False):
        super().__init__()
        self.out_channels = out_channels
        self.se_fc1 = nn.Linear(self.out_channels, self.out_channels//r)
        self.se_fc2 = nn.Linear(self.out_channels//r, self.out_channels)
        self.se_activation = nn.ReLU()

    def forward(self, out, *, mask=None):
        se = out.mean(-1)  # (n_sample, n_channel)
        se = self.se_fc1(se)
        se = self.se_activation(se)
        se = self.se_fc2(se)
        se = torch.sigmoid(se) # (n_sample, n_channel)
        out = torch.einsum('abc,ab->abc', out, se)
        return out,se

# class SHECGNet(nn.Module):
#     def __init__(self, n_classes):
#         super(SHECGNet, self).__init__()
#         self.signalFea = Net1D(
#             in_channels=12,
#             base_filters=64,  # 32 64
#             ratio=1,
#             filter_list=[64, 160, 160, 400, 400, 1024, 1024],
#             m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
#             kernel_size=16,
#             stride=2,
#             groups_width=16,
#             verbose=False,
#             use_bn=False,
#             use_do=False,
#             n_classes=n_classes)
#         self.imageFea = ResNet(BasicBlock, [3, 4, 6, 3],num_classes=n_classes)
#         # cfgs = [
#         #     # t, c, n, s, SE
#         #     [1, 24, 2, 1, 0],
#         #     [4, 48, 4, 2, 0],
#         #     [4, 64, 4, 2, 0],
#         #     [4, 128, 6, 2, 1],
#         #     [6, 160, 9, 1, 1],
#         #     [6, 256, 15, 2, 1],
#         # ]
#         # self.imageFea = EffNetV2(cfgs, num_classes=n_classes)
#
#         self.image_trans = nn.Sequential(
#             nn.Linear(in_features=180, out_features=32),
#             nn.BatchNorm1d(512),
#             nn.ReLU(inplace=True)
#         )
#         self.signal_trans = nn.Sequential(
#             nn.Conv1d(1024, 512, kernel_size=1),
#             nn.Linear(in_features=20, out_features=32),
#             nn.BatchNorm1d(512),
#             nn.ReLU(inplace=True)
#         )
#
#         self.cross_attn = CrossAttnBlock(
#             dim=512, num_heads=8, mlp_ratio=4, qkv_bias=True,is_tanh=True)
#         self.cross_self_attn = CrossAttnBlock(
#             dim=512, num_heads=8, mlp_ratio=4, qkv_bias=True)
#         self.image_attn = CrossAttnBlock(
#             dim=512, num_heads=8, mlp_ratio=4, qkv_bias=True)
#         self.image_conv = nn.Conv1d(32, 32, kernel_size=1)
#
#         self.down_image = nn.Linear(32, 1)
#         self.down_signal = nn.Linear(32, 1)
#         self.image_block = nn.Sequential(
#             nn.Linear(512, 128),
#             nn.ReLU(inplace=True),
#             nn.Linear(128, 512)
#         )
#         self.signal_block = nn.Sequential(
#             nn.Linear(512, 128),
#             nn.ReLU(inplace=True),
#             nn.Linear(128, 512)
#         )
#
#         self.signal_bn = nn.BatchNorm1d(512)
#         self.signal_relu = nn.ReLU(inplace=True)
#         self.image_bn = nn.BatchNorm1d(512)
#         self.image_relu = nn.ReLU(inplace=True)
#
#
#         self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
#         self.gate_param = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
#         self.image_dense = nn.Linear(512, n_classes)
#         self.signal_dense = nn.Linear(512, n_classes)
#
#     def forward(self,signal, ecgImage):
#         image_fea = self.imageFea(ecgImage)
#         signal_fea = self.signalFea(signal)
#         # resnet_fea = image_fea
#         #-----------------------转换结构---------------------------------------
#         image_fea = image_fea.flatten(2)
#         image_fea = self.image_trans(image_fea)  #[32,512,32]
#         signal_fea = self.signal_trans(signal_fea) #[32,512,32]
#         signal_fea = signal_fea.transpose(1, 2) #[32,32,512]
#         image_fea = image_fea.transpose(1, 2) #[32,32,512]
#         # ---------------------------------------------------------------------
#         cross_fea, _ = self.cross_attn(signal_fea, image_fea) #[32,32,512],[32,32,512]
#         cross_fea, _ = self.cross_self_attn(cross_fea, cross_fea)
#         image_fea, _ = self.cross_attn(image_fea, image_fea)
#
#         cross_fea = cross_fea.transpose(1, 2) #[32,512,32]
#         image_fea = image_fea.transpose(1, 2) #[32,512,32]
#
#         #--------------------------------代理头---------------------------------------
#         cross_agent = cross_fea
#         cross_agent = cross_agent.mean(dim=2)
#         cross_agent = self.signal_bn(cross_agent)
#         cross_agent = self.signal_relu(cross_agent)
#
#         image_agent = image_fea
#         image_agent = image_agent.mean(dim=2)
#         image_agent = self.image_bn(image_agent)
#         image_agent = self.image_relu(image_agent)
#         #------------------------------------------------------------------------------
#
#         cross_fea = self.down_signal(cross_fea) #[32,512,1]
#         cross_fea = cross_fea.squeeze()
#         #
#         image_fea = self.down_image(image_fea) #[32,512,1]
#         image_fea = image_fea.squeeze()
#
#
#         signal_output = self.signal_dense(cross_fea)
#         image_output = self.image_dense(image_fea)
#
#         ret = {
#             'cross_fea': cross_agent,
#             'image_fea': image_agent,
#             "signal_output": signal_output,
#             "image_output": image_output
#         }
#         return ret

#----------------------最终版本----------------------------
class SHECGNet(nn.Module):
    def __init__(self, n_classes):
        super(SHECGNet, self).__init__()
        self.signalFea = Net1D(
            in_channels=12,
            base_filters=64,  # 32 64
            ratio=1,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16,
            stride=2,
            groups_width=16,
            verbose=False,
            use_bn=False,
            use_do=False,
            n_classes=n_classes)
        self.imageFea = ResNet(BasicBlock, [3, 4, 6, 3],num_classes=n_classes)
        # cfgs = [
        #     # t, c, n, s, SE
        #     [1, 24, 2, 1, 0],
        #     [4, 48, 4, 2, 0],
        #     [4, 64, 4, 2, 0],
        #     [4, 128, 6, 2, 1],
        #     [6, 160, 9, 1, 1],
        #     [6, 256, 15, 2, 1],
        # ]
        # self.imageFea = EffNetV2(cfgs, num_classes=n_classes)
        # self.imageFea = DenseNet(growth_rate=32, block_config=(6, 12, 24, 16), num_init_features=64)

        self.image_trans = nn.Sequential(
            # nn.Conv1d(1024, 512, kernel_size=1),
            nn.Linear(in_features=180, out_features=32),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True)
        )
        self.signal_trans = nn.Sequential(
            nn.Conv1d(1024, 512, kernel_size=1),
            nn.Linear(in_features=20, out_features=32),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True)
        )
        self.signal_se = SEAttn()
        self.image_se = SEAttn()

        self.down_image = nn.Linear(32, 1)
        self.down_signal = nn.Linear(32, 1)

        self.image_dense = nn.Linear(512, n_classes)
        self.signal_dense = nn.Linear(512, n_classes)

#-------------------代理头---------------------------------------------
        self.agent_down_image = nn.Linear(32, 1)
        self.agent_down_signal = nn.Linear(32, 1)
        self.agent_image_dense = nn.Linear(512, n_classes)
        self.agent_signal_dense = nn.Linear(512, n_classes)
#-----------------------------------------------------------------------
    def forward(self,signal, ecgImage):
        image_fea = self.imageFea(ecgImage)
        signal_fea = self.signalFea(signal)
        signal_fea = self.signal_trans(signal_fea) #[32,512,32]
        signal_fea,signal_we = self.signal_se(signal_fea)
        signal_fea = choose_chan(signal_we, signal_fea)
        signal_fea = self.down_signal(signal_fea) #[32,512,1]
        signal_fea = signal_fea.squeeze()
        signal_output = self.signal_dense(signal_fea)


        image_fea = image_fea.flatten(2)
        image_fea = self.image_trans(image_fea)  #[32,512,32]
        image_fea,image_we = self.image_se(image_fea)
        # agent_image_fea = image_fea
        image_fea = choose_chan(image_we, image_fea)
        image_fea = self.down_image(image_fea) #[32,512,1]
        image_fea = image_fea.squeeze()
        image_output = self.image_dense(image_fea)

        # --------------------------------代理头---------------------------------------
        # agent_signal_fea = choose_chan(signal_we,agent_signal_fea)
        # agent_signal_fea = self.agent_down_signal(agent_signal_fea) #[32,512,1]
        # agent_signal_fea = agent_signal_fea.squeeze()
        # agent_signal_output = self.agent_signal_dense(agent_signal_fea)
        #
        # agent_image_fea = choose_chan(image_we, agent_image_fea)
        # agent_image_fea = self.agent_down_image(agent_image_fea) #[32,512,1]
        # agent_image_fea = agent_image_fea.squeeze()
        # agent_image_output = self.agent_image_dense(agent_image_fea)
        # ------------------------------------------------------------------------------

        ret = {
            'cross_fea': signal_output,
            'image_fea': image_output,
            "signal_output": signal_output,
            "image_output": image_output
        }
        return ret

# #----------------------单独训练Net1D和resnet34----------------------------
# class SHECGNet(nn.Module):
#     def __init__(self, n_classes):
#         super(SHECGNet, self).__init__()
#         self.signalFea = Net1D(
#             in_channels=12,
#             base_filters=64,  # 32 64
#             ratio=1,
#             filter_list=[64, 160, 160, 400, 400, 1024, 1024],
#             m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
#             kernel_size=16,
#             stride=2,
#             groups_width=16,
#             verbose=False,
#             use_bn=False,
#             use_do=False,
#             n_classes=n_classes)
#         self.dense = nn.Linear(1024, n_classes)
#         self.imageFea = ResNet(BasicBlock, [3, 4, 6, 3],num_classes=n_classes)
#         # self.imageFea = DenseNet(growth_rate=32, block_config=(6, 12, 24, 16), num_init_features=64,num_classes=n_classes)
#         # cfgs = [
#         #     # t, c, n, s, SE
#         #     [1, 24, 2, 1, 0],
#         #     [4, 48, 4, 2, 0],
#         #     [4, 64, 4, 2, 0],
#         #     [4, 128, 6, 2, 1],
#         #     [6, 160, 9, 1, 1],
#         #     [6, 256, 15, 2, 1],
#         # ]
#         # self.imageFea = EffNetV2(cfgs, num_classes=n_classes)
#         # self.cross_attn = CrossAttnBlock(
#         #     dim=dim, num_heads=num_heads, mlp_ratio=4, qkv_bias=True)
#
#
#     def forward(self,signal, ecgImage):
#         image_output = self.imageFea(ecgImage)
#         # signal_output = self.signalFea(signal)
#         # signal_output = self.dense(signal_output)
#         ret = {
#             'cross_fea': image_output,
#             'image_fea': image_output,
#             "signal_output": image_output,
#             "image_output": image_output
#         }
#         return ret


# class SHECG_VizNet(nn.Module):
#     def __init__(self, n_classes):
#         super(SHECG_VizNet, self).__init__()
#         self.imageFea = ResNet(BasicBlock, [3, 4, 6, 3],num_classes=n_classes)
#         self.image_trans = nn.Sequential(
#             nn.Linear(in_features=180, out_features=32),
#             nn.BatchNorm1d(512),
#             nn.ReLU(inplace=True)
#         )
#
#         self.image_se = SEAttn()
#         self.down_image = nn.Linear(32, 1)
#         self.image_dense = nn.Linear(512, n_classes)
#
# #-----------------------------------------------------------------------
#     def forward(self, ecgImage):
#         image_fea = self.imageFea(ecgImage)
#         image_fea = image_fea.flatten(2)
#         image_fea = self.image_trans(image_fea)  #[32,512,32]
#         image_fea,image_we = self.image_se(image_fea)
#         image_fea = choose_chan(image_we, image_fea)
#         image_fea = self.down_image(image_fea) #[32,512,1]
#         image_fea = image_fea.squeeze()
#         image_output = self.image_dense(image_fea)
#         return image_output

class SHECG_VizNet(nn.Module):
    def __init__(self, n_classes):
        super(SHECG_VizNet, self).__init__()
        self.imageFea = ResNet(BasicBlock, [3, 4, 6, 3],num_classes=n_classes)

    def forward(self,ecgImage):
        image_output = self.imageFea(ecgImage)
        return image_output
