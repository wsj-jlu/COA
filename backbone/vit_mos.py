from __future__ import absolute_import, division, print_function
# --------------------------------------------------------
# References:
# https://github.com/jxhe/unify-parameter-efficient-tuning
# --------------------------------------------------------

import math
import torch
import torch.nn as nn
from timm.models.layers import DropPath
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# DeiT: https://github.com/facebookresearch/deit
# MAE: https://github.com/facebookresearch/mae
# --------------------------------------------------------
import timm
from functools import partial
from collections import OrderedDict
import torch
import torch.nn as nn
from timm.models.vision_transformer import PatchEmbed
from timm.models.registry import register_model

import logging
import os
from collections import OrderedDict
import torch
import copy
import torch.nn.functional as F

import math


    
class Adapter(nn.Module):  
    def __init__(self,
                 config=None,
                 d_model=None,
                 bottleneck=None,
                 dropout=0.0,
                 init_option="bert",
                 adapter_scalar="1.0",
                 adapter_layernorm_option="in"):
        super().__init__()
        self.n_embd = config.d_model if d_model is None else d_model
        self.down_size = config.attn_bn if bottleneck is None else bottleneck

        #_before
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)
        

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.ReLU()  
        self.up_proj = nn.Linear(self.down_size, self.n_embd)

        self.dropout = dropout


    def forward(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == 'in':
            x = self.adapter_layer_norm_before(x)
        down = self.down_proj(x)
        down = self.non_linear_func(down)
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down)

        up = up * self.scale

        if self.adapter_layernorm_option == 'out':
            up = self.adapter_layer_norm_before(up)

        if add_residual:
            output = up + residual
        else:
            output = up

        return output

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.,):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)


    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(self, x):
        B, N, C = x.shape

        q = self.q_proj(x)
        k = self._shape(self.k_proj(x), -1, B).view(B * self.num_heads, -1, self.head_dim)
        v = self._shape(self.v_proj(x), -1, B).view(B * self.num_heads, -1, self.head_dim)
        q = self._shape(q, N, B).view(B * self.num_heads, -1, self.head_dim)

        # attn = (q @ k.transpose(-2, -1)) * self.scale
        attn_weights = torch.bmm(q, k.transpose(1, 2)) * self.scale

        attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_probs = self.attn_drop(attn_weights)
        attn_output = torch.bmm(attn_probs, v)

        attn_output = attn_output.view(B, self.num_heads, N, self.head_dim)
        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(B, N, C)

        x = self.proj(attn_output)
        x = self.proj_drop(x)

        return x

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, config=None, layer_id=None):
        super().__init__()
        self.config = config
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.fc1 = nn.Linear(dim, mlp_hidden_dim)
        self.fc2 = nn.Linear(mlp_hidden_dim, dim)
        self.act = act_layer()
        self.mlp_drop = nn.Dropout(drop)


        # 根据层ID判断是否启用VPT
        self.use_vpt = layer_id in config.vpt_layers
        # 根据层ID判断是否启用Adapter
        self.use_adapter = layer_id in config.adapter_layers

        # VPT组件（仅当需要时初始化）
        if self.use_vpt:
            self.layer_id = layer_id
            self.channel_wise_mlp_vpt = nn.Sequential(nn.Conv1d(in_channels=768,out_channels=768,kernel_size=197,groups=768),)
            

    def forward(self, x, adapt=None,task_emb=None ,cfg=None):

        # ==================== vpt处理分支 ====================
        B, N, D = x.shape
        #if self.use_vpt:
        #    new_prompts = self._generate_prompts(x, cfg)  # [B, 1, D]
        #    x = torch.cat([x[:, :1], x[:, 1:-self.num_vpt_tokens], new_prompts], dim=1)
        

        # ==================== Attention处理 ====================
        x = x + self.drop_path(self.attn(self.norm1(x)))
        residual = x
        # ==================== MLP处理 ====================
        x = self.mlp_drop(self.act(self.fc1(self.norm2(x))))
        x = self.drop_path(self.mlp_drop(self.fc2(x)))
        # ==================== Adapter处理 ====================
        adapter_prompt = None  # 初始化
        if self.use_adapter and adapt is not None:
            adapt_x = adapt(x, add_residual=False)
            if self.use_vpt:
                adapter_prompt = self.act(adapt_x).mean(dim=1, keepdim=True)
        else:
            adapt_x = None
            # print("use PTM backbone without adapter.")

        if adapt_x is not None:
            if self.config.ffn_adapt:
                if self.config.ffn_option == 'sequential':
                    x = adapt(x)
                elif self.config.ffn_option == 'parallel':
                    x = x + adapt_x
                else:
                    raise ValueError(self.config.ffn_adapt)

        x = residual + x
        if self.use_vpt:          
            if adapter_prompt is None:
                # 直接用全零或者重复class token填充
                adapter_prompt = torch.zeros((x.shape[0], 1, x.shape[2]), device=x.device, dtype=x.dtype)          
            x = torch.cat([x[:, :1], x[:, 1:-1], adapter_prompt], dim=1)
        return x
    

    
    #def _generate_prompts(self, x, cfg): #MLP直接输出，效果不错
    #线性：
        #100-10 epoch: 94.323  [94.6, 95.47, 92.9]
        #100轮可能过拟合了
        #80-10 epoch：95.223  [96.2, 96.27, 93.2]
        #80-05 epoch  95.30   [96.2, 96.4, 93.3]
        #60-10 epoch： 94.91  [96.4, 95.73, 92.6]
        #50-10 epoch： 95.11  [96.6, 95.33, 93.4]
        #40-05 epoch：
    #独立特征维度建模方案
       # if not self.use_vpt:
        #    return x[:, -self.num_vpt_tokens:]
    
        #B, N, D = x.shape  # [48,199,768]
        #base_tokens = x[:, :197, :]  # [B,197,D]
    
        # 重组维度：将特征维度作为通道 [B,197,768] → [B,768,197]
        #x_rearranged = base_tokens.permute(0, 2, 1)  # 现在每个768维度独立处理
    
        # 使用1D卷积实现"197输入→1输出"的768次独立计算
        #prompt = self.channel_wise_mlp_vpt(x_rearranged)  # [B,768,1]

        # 恢复维度 [B,1,768]
        #return prompt.permute(0, 2, 1)

class VisionTransformer(nn.Module):
    """ Vision Transformer with support for global average pooling
    """
    def __init__(self, global_pool=False, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, representation_size=None, distilled=False,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., embed_layer=PatchEmbed, norm_layer=None,
                 act_layer=None, weight_init='', tuning_config=None):
        super().__init__()

        self.tuning_config = tuning_config
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_tokens = 2 if distilled else 1
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.patch_embed = embed_layer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens + self.tuning_config.vpt_num, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.Sequential(*[
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer,
                config=tuning_config, layer_id=i,
            )
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        # Representation layer
        if representation_size and not distilled:
            self.num_features = representation_size
            self.pre_logits = nn.Sequential(OrderedDict([
                ('fc', nn.Linear(embed_dim, representation_size)),
                ('act', nn.Tanh())
            ]))
        else:
            self.pre_logits = nn.Identity()

        # Classifier head(s)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()
        self.head_dist = None
        if distilled:
            self.head_dist = nn.Linear(self.embed_dim, self.num_classes) if num_classes > 0 else nn.Identity()

        # self.init_weights(weight_init)

        ######### MAE begins ############
        self.global_pool = global_pool
        if self.global_pool:
            self.fc_norm = norm_layer(embed_dim)

            del self.norm  # remove the original norm

        ######## Adapter begins #########
        if tuning_config.vpt_on:
            assert tuning_config.vpt_num > 0, tuning_config.vpt_num
            
            self.embeddings = nn.ParameterList([
                nn.Parameter(torch.empty(1, self.tuning_config.vpt_num, embed_dim)) 
                if i in tuning_config.vpt_layers else nn.Parameter(torch.zeros(1,1,1))  # dummy
                for i in range(depth)
            ])
            for eee in self.embeddings:
                torch.nn.init.xavier_uniform_(eee.data)
         
        self.config = tuning_config
        self._device = tuning_config._device
        self.adapter_list = nn.ModuleList()
        self.cur_adapter = nn.ModuleList()
        self.global_adapter = None  # 新增global_adapter属性
        
        self.down_weight_sum = [[] for i in range(len(self.blocks))] # prefix sum of the adapter weights
        self.down_bias_sum = [[] for i in range(len(self.blocks))]
        self.up_weight_sum = [[] for i in range(len(self.blocks))]
        self.up_bias_sum = [[] for i in range(len(self.blocks))]

        self.current_task = 0  # 新增任务计数器
        
        self.init_adapters()



    def init_adapters(self):
        config = self.config
        self.cur_adapter = nn.ModuleList()
        for layer_idx in range(len(self.blocks)):
                if layer_idx in self.config.adapter_layers:
                    adapter = Adapter(self.config, dropout=0.1, bottleneck=config.ffn_num,
                                    init_option=config.ffn_adapter_init_option,
                                    adapter_scalar=config.ffn_adapter_scalar,
                                    adapter_layernorm_option=config.ffn_adapter_layernorm_option,
                                    ).to(self._device)
                else:
                    adapter = nn.Identity()  # 占位
                self.cur_adapter.append(adapter)
        self.cur_adapter.requires_grad_(True)


    def init_weights(self, mode=''):
        raise NotImplementedError()

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token', 'dist_token'}

    def get_classifier(self):
        if self.dist_token is None:
            return self.head
        else:
            return self.head, self.head_dist

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        if self.num_tokens == 2:
            self.head_dist = nn.Linear(self.embed_dim, self.num_classes) if num_classes > 0 else nn.Identity()

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
    
        for name, param in self.named_parameters():
            parts = name.split('.')
            layer_id = None
            # 处理不同参数路径的层ID解析
            if parts[0] == 'blocks' and parts[1].isdigit():
                layer_id = int(parts[1])
            elif parts[0] == 'cur_adapter' and parts[1].isdigit():
                layer_id = int(parts[1])
            
            # 解冻条件判断
            condition = False
            if layer_id is not None:
                # 解冻VPT参数（位于blocks中的层）
                #if self.current_task == 0 and ('vpt_mlp' in parts or 'vpt_downsample' in parts) and layer_id in self.config.vpt_layers:
                if (
                    (self.current_task == 0 or (self.current_task > 0 and layer_id >= 6))  # 修改条件
                    and ('vpt_mlp' in parts or 'vpt_downsample' in parts)
                    and layer_id in self.config.vpt_layers
                ):
                    condition = True
                # 解冻Adapter参数（位于cur_adapter中的层）
                elif 'cur_adapter' in parts and layer_id in self.config.adapter_layers:
                    condition = True
        
            # Head参数始终解冻
            if 'head' in parts:
                condition = True
        
            if condition:
                param.requires_grad = True

    def adapter_merge(self):
        adapter_momentum = self.config.adapter_momentum
        if len(self.adapter_list) == 0 or adapter_momentum == 0:
            pass
        else:   
            self.cur_adapter = self.reweight_adapter(self.cur_adapter, len(self.adapter_list))

    def adapter_update(self):
        new_adapters = nn.ModuleList()
        for layer_idx, adapter in enumerate(self.cur_adapter):
            if layer_idx in self.config.adapter_layers and isinstance(adapter, Adapter):
                new_adapters.append(copy.deepcopy(adapter))
            else:
                new_adapters.append(nn.Identity())  
            
        self.adapter_list.append(new_adapters)
        self.sum_adapter_param()
        self.compute_global_adapter()  # 新增调用
    
    def compute_global_adapter(self):
        """计算所有adapter的平均参数作为global adapter"""
        if len(self.adapter_list) == 0:
            self.global_adapter = None
            return

        # 初始化global adapter结构
        global_adapters = nn.ModuleList()
        for layer_idx in range(len(self.blocks)):
            if layer_idx not in self.config.adapter_layers:
                global_adapters.append(nn.Identity())
                continue
            
            # 收集所有任务的该层adapter参数
            adapters = []
            for task_adapters in self.adapter_list:
                adapter = task_adapters[layer_idx]
                if isinstance(adapter, Adapter):
                    adapters.append(adapter)
            
            if not adapters:  # 没有有效adapter
                global_adapters.append(nn.Identity())
                continue

            # 计算参数平均值
            down_weights = torch.stack([a.down_proj.weight.data for a in adapters])
            down_bias = torch.stack([a.down_proj.bias.data for a in adapters])
            up_weights = torch.stack([a.up_proj.weight.data for a in adapters])
            up_bias = torch.stack([a.up_proj.bias.data for a in adapters])
            
            # 处理scale参数（根据类型不同处理）
            if isinstance(adapters[0].scale, nn.Parameter):
                scales = torch.stack([a.scale.data for a in adapters])
            else:
                scales = torch.tensor([a.scale for a in adapters], 
                                    device=adapters[0].down_proj.weight.device)

            # 创建平均后的adapter
            avg_adapter = Adapter(
                config=self.config,
                d_model=self.embed_dim,
                bottleneck=self.config.ffn_num,
                dropout=0.1,
                init_option=self.config.ffn_adapter_init_option,
                adapter_scalar="learnable_scalar" if isinstance(scales, torch.Tensor) else str(scales.mean().item()),
                adapter_layernorm_option=self.config.ffn_adapter_layernorm_option
            ).to(self._device)
            
            # 设置平均参数
            avg_adapter.down_proj.weight.data = down_weights.mean(dim=0)
            avg_adapter.down_proj.bias.data = down_bias.mean(dim=0)
            avg_adapter.up_proj.weight.data = up_weights.mean(dim=0)
            avg_adapter.up_proj.bias.data = up_bias.mean(dim=0)
            
            # 处理scale参数
            if isinstance(avg_adapter.scale, nn.Parameter):
                avg_adapter.scale.data = scales.mean(dim=0)
            else:
                avg_adapter.scale = scales.mean().item()
            
            global_adapters.append(avg_adapter)
        
        self.global_adapter = global_adapters


    def sum_adapter_param(self):      
        for layer_idx in range(len(self.blocks)):
            if layer_idx not in self.config.adapter_layers:
                print("错误1 in vit_mos")
                continue
            
            current_adapter = self.cur_adapter[layer_idx]
            if not isinstance(current_adapter, Adapter):
                print("错误2 in vit_mos")
                continue
        
            current_down_w = self.cur_adapter[layer_idx].down_proj.weight.data
            current_down_b = self.cur_adapter[layer_idx].down_proj.bias.data
            current_up_w = self.cur_adapter[layer_idx].up_proj.weight.data
            current_up_b = self.cur_adapter[layer_idx].up_proj.bias.data


            if len(self.down_weight_sum[layer_idx]) > 0:
                self.down_weight_sum[layer_idx].append(current_down_w + self.down_weight_sum[layer_idx][-1])
                self.down_bias_sum[layer_idx].append(current_down_b + self.down_bias_sum[layer_idx][-1])
                self.up_weight_sum[layer_idx].append(current_up_w + self.up_weight_sum[layer_idx][-1])
                self.up_bias_sum[layer_idx].append(current_up_b + self.up_bias_sum[layer_idx][-1])
            else:
                self.down_weight_sum[layer_idx].append(current_down_w)
                self.down_bias_sum[layer_idx].append(current_down_b)
                self.up_weight_sum[layer_idx].append(current_up_w)
                self.up_bias_sum[layer_idx].append(current_up_b)

    def reweight_adapter(self, adapter, idx):
        momentum = self.config.adapter_momentum
        if momentum == 0 or idx == 0:
            return adapter

        for layer_idx in range(len(self.blocks)):
            if layer_idx not in self.config.adapter_layers:
                continue
        
            if idx <= len(self.adapter_list):
                history_adapters = self.adapter_list[idx-1][layer_idx]
                if not isinstance(history_adapters, Adapter):
                    continue


            if len(self.down_weight_sum[layer_idx]) >= idx:
                prev_down_w = self.down_weight_sum[layer_idx][idx-1] / idx
                prev_down_b = self.down_bias_sum[layer_idx][idx-1] / idx
                prev_up_w = self.up_weight_sum[layer_idx][idx-1] / idx
                prev_up_b = self.up_bias_sum[layer_idx][idx-1] / idx

                adapter[layer_idx].down_proj.weight.data = (1 - momentum) * adapter[layer_idx].down_proj.weight.data + momentum * prev_down_w
                adapter[layer_idx].down_proj.bias.data = (1 - momentum) * adapter[layer_idx].down_proj.bias.data + momentum * prev_down_b
                adapter[layer_idx].up_proj.weight.data = (1 - momentum) * adapter[layer_idx].up_proj.weight.data + momentum * prev_up_w
                adapter[layer_idx].up_proj.bias.data = (1 - momentum) * adapter[layer_idx].up_proj.bias.data + momentum * prev_up_b

        return adapter

    def forward_features(self, x, adapter_id, train):       
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  
        # 初始提示符用零填充
        prompts = torch.zeros(B, self.tuning_config.vpt_num, self.embed_dim).to(x.device)
        # 拼接顺序: CLS + 图像块 + 提示符
        x = torch.cat([cls_tokens, x, prompts], dim=1)  # [B, 1+196+10=207, 768]

        x = x + self.pos_embed
        x = self.pos_drop(x)
        if adapter_id == -2:  # 使用global adapter的特殊标识
            #print("adapter_id == -2 : global adapter")
            if self.global_adapter is None:
                x = self.blocks(x)
            else:
                for layer_idx, blk in enumerate(self.blocks):
                    x = blk(x, self.global_adapter[layer_idx])
        elif adapter_id == -1:
            x = self.blocks(x)
        else:
            for layer_idx, blk in enumerate(self.blocks):
                if train:
                    orig_adapter = self.cur_adapter
                    momentum_adapter = self.reweight_adapter(orig_adapter, adapter_id)
                    
                    x = blk(x, momentum_adapter[layer_idx])
                else:
                    if adapter_id == len(self.adapter_list):
                        orig_adapter = self.cur_adapter
                        momentum_adapter = self.reweight_adapter(orig_adapter, adapter_id)
                        
                        x = blk(x, momentum_adapter[layer_idx])

                    elif adapter_id < len(self.adapter_list):
                        orig_adapter = self.adapter_list[adapter_id]
                        momentum_adapter = self.reweight_adapter(orig_adapter, adapter_id)
                        
                        x = blk(x, momentum_adapter[layer_idx])
                    else:
                        raise ValueError("adapter_id is wrong.")

        if self.global_pool:
            x = x[:, 1:, :].mean(dim=1)  # global pool without cls token
            outcome = self.fc_norm(x)
        else:
            x = self.norm(x)
            outcome = x[:, 0]

        res = dict()
        res['x'] = outcome
        res['pre_logits'] = outcome
        res['features'] = outcome
        
        return res

    def forward_head(self, res):
        x = res['x']
        res['logits'] = self.head(x)
        return res  

    def forward(self, x, adapter_id=-1, train=False, fc_only=False):
        if fc_only:
            res = dict()
            res['logits'] = self.head(x)
            return res
        
        res = self.forward_features(x, adapter_id, train)
        res = self.forward_head(res)
        
        return res
    
    def get_global_adapter(self):
        """获取全局适配器用于推理"""
        return self.global_adapter

    def forward_with_global(self, x):
        """使用全局适配器的专用forward方法"""
        return self.forward(x, adapter_id=-2)


def vit_base_patch16_224_in21k_mos(pretrained=False, **kwargs):
    
    model = VisionTransformer(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, 
        mlp_ratio=4, qkv_bias=True,norm_layer=partial(nn.LayerNorm, eps=1e-6), 
        **kwargs
    )
    
    #print(model)
    
    checkpoint_model = timm.create_model("vit_base_patch16_224_in21k", pretrained=True, num_classes=kwargs['num_classes'])
    state_dict = checkpoint_model.state_dict()

    original_pos_embed = state_dict['pos_embed']
    new_pos_embed = torch.zeros(1, 198, 768)
    new_pos_embed[:, :197] = original_pos_embed[:, :197]  # 保留原位置编码
    state_dict['pos_embed'] = new_pos_embed  # 新增部分保持为0


    for key in list(state_dict.keys()):
        if 'qkv.weight' in key:
            qkv_weight = state_dict.pop(key)
            q_weight = qkv_weight[:768]
            k_weight = qkv_weight[768:768*2]
            v_weight = qkv_weight[768*2:]
            state_dict[key.replace('qkv.weight', 'q_proj.weight')] = q_weight
            state_dict[key.replace('qkv.weight', 'k_proj.weight')] = k_weight
            state_dict[key.replace('qkv.weight', 'v_proj.weight')] = v_weight
        elif 'qkv.bias' in key:
            qkv_bias = state_dict.pop(key)
            q_bias = qkv_bias[:768]
            k_bias = qkv_bias[768:768*2]
            v_bias = qkv_bias[768*2:]
            state_dict[key.replace('qkv.bias', 'q_proj.bias')] = q_bias
            state_dict[key.replace('qkv.bias', 'k_proj.bias')] = k_bias
            state_dict[key.replace('qkv.bias', 'v_proj.bias')] = v_bias
    # second, modify the mlp.fc.weight to match fc.weight
    for key in list(state_dict.keys()):
        if 'mlp.fc' in key:
            fc_weight = state_dict.pop(key)
            state_dict[key.replace('mlp.', '')] = fc_weight

    msg = model.load_state_dict(state_dict, strict=False)
    print("msg:",msg)

    # freeze all but the adapter and head
    for name, p in model.named_parameters():
        if 'head' in name or 'adapter' in name or 'vpt' in name:
            p.requires_grad = True
    return model

