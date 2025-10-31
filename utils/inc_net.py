import copy
import logging
import torch
from torch import nn
from backbone.linears import SimpleLinear, SplitCosineLinear, CosineLinear
from backbone.vit_mos import Adapter
import timm

def get_backbone(args, pretrained=False):
    name = args["backbone_type"].lower()
    if 'mos' in name:
        ffn_num = args["ffn_num"]
        if args["model_name"] == "mos":
            from backbone import vit_mos
            from easydict import EasyDict
            tuning_config = EasyDict(
                # AdaptFormer
                ffn_adapt=True,
                ffn_option="parallel",
                ffn_adapter_layernorm_option="none",
                ffn_adapter_init_option="lora",
                ffn_adapter_scalar="0.1",
                ffn_num=ffn_num,
                d_model=768,
                _device = args["device"][0],
                adapter_momentum = args["adapter_momentum"],
                # VPT related
                vpt_on = args["vpt_on"],
                vpt_num = args["vpt_num"],
                # vpt related
                NUM_VPT_TOKENS = args["NUM_VPT_TOKENS"],
                CURRENT_LAMBDA = args["CURRENT_LAMBDA"],
                SIM_LAMBDA = args["SIM_LAMBDA"],
                TASK_EMB = args["TASK_EMB"],
                # 在tuning_config中应包含以下参数
                vpt_layers = args["vpt_layers"],  # 前4层使用VPT
                adapter_layers = args["adapter_layers"]  # 后8层使用Adapter 

            )
            if name == "vit_base_patch16_224_mos":
                model = vit_mos.vit_base_patch16_224_mos(num_classes=args["nb_classes"],
                    global_pool=False, drop_path_rate=0.0, tuning_config=tuning_config)
            elif name == "vit_base_patch16_224_in21k_mos":
                model = vit_mos.vit_base_patch16_224_in21k_mos(num_classes=args["nb_classes"],
                    global_pool=False, drop_path_rate=0.0, tuning_config=tuning_config)


            else:
                raise NotImplementedError("Unknown type {}".format(name))
            return model
        else:
            raise NotImplementedError("Inconsistent model name and model type")
    else:
        raise NotImplementedError("Unknown type {}".format(name))


class BaseNet(nn.Module):
    def __init__(self, args, pretrained):
        super(BaseNet, self).__init__()

        print('This is for the BaseNet initialization.')
        self.backbone = get_backbone(args, pretrained)
        print('After BaseNet initialization.')
        self.fc = None
        self._device = args["device"][0]

        if 'resnet' in args['backbone_type']:
            self.model_type = 'cnn'
        else:
            self.model_type = 'vit'

    @property
    def feature_dim(self):
        return self.backbone.out_dim

    def extract_vector(self, x):
        if self.model_type == 'cnn':
            self.backbone(x)['features']
        else:
            return self.backbone(x)

    def forward(self, x):
        if self.model_type == 'cnn':
            x = self.backbone(x)
            out = self.fc(x['features'])
            """
            {
                'fmaps': [x_1, x_2, ..., x_n],
                'features': features
                'logits': logits
            }
            """
            out.update(x)
        else:
            x = self.backbone(x)
            out = self.fc(x)
            out.update({"features": x})

        return out

    def update_fc(self, nb_classes):
        pass

    def generate_fc(self, in_dim, out_dim):
        pass

    def copy(self):
        return copy.deepcopy(self)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

        return self

class MOSNet(nn.Module):
    def __init__(self, args, pretrained):
        super(MOSNet, self).__init__()
        self.backbone = get_backbone(args, pretrained)
        self.backbone.out_dim = 768
        self.fc = None
        self._device = args["device"][0]
        self.args = args

    @property
    def feature_dim(self):
        return self.backbone.out_dim

    def update_fc(self, nb_classes, nextperiod_initialization=None):
        fc = self.generate_fc(self.feature_dim, nb_classes).to(self._device)
        if self.fc is not None:
            nb_output = self.fc.out_features
            weight = copy.deepcopy(self.fc.weight.data)
            fc.sigma.data = self.fc.sigma.data
            if nextperiod_initialization is not None:
                weight = torch.cat([weight, nextperiod_initialization])
            else:
                weight = torch.cat([weight, torch.zeros(nb_classes - nb_output, self.feature_dim).to(self._device)])
            fc.weight = nn.Parameter(weight)
        del self.fc
        self.fc = fc.requires_grad_(False)
    
    def generate_fc(self, in_dim, out_dim):
        fc = CosineLinear(in_dim, out_dim)
        return fc
    
    def forward_orig(self, x):
        features = self.backbone(x, adapter_id=0)['features']
        res = dict()
        res['features'] = features
        res['logits'] = self.fc(features)['logits']       
        return res
    
    def forward_global(self, x):
        features = self.backbone(x, adapter_id=-2)['features']
        res = dict()
        res['features'] = features
        res['logits'] = self.fc(features)['logits']       
        return res
        
    def forward_global_old(self, x):
        # 保存原始参数
        original_params = {}
        print("MOSNet:forward_global")
        for layer_idx in range(12):
            if layer_idx not in self.backbone.cur_adapter:
                #print(f"层 {layer_idx} 不在 cur_adapter 中，跳过")
                continue

            adapter = self.backbone.cur_adapter[layer_idx]
            if not isinstance(adapter, Adapter):
                print(f"层 {layer_idx} 的适配器类型错误（实际类型：{type(adapter)}）")
                continue
            original_params[layer_idx] = {  # 保存原始参数
                'down_w': adapter.down_proj.weight.data.clone(),
                'down_b': adapter.down_proj.bias.data.clone(),
                'up_w': adapter.up_proj.weight.data.clone(),
                'up_b': adapter.up_proj.bias.data.clone(),
            }
            avg_down_w, avg_down_b, avg_up_w, avg_up_b = None, None, None, None
            print(len(self.down_weight_sum[layer_idx]))
            if len(self.down_weight_sum[layer_idx]) > 0:
                num_adapters = len(self.down_weight_sum[layer_idx])
                adapter.down_proj.weight.data = self.down_weight_sum[layer_idx][-1] / num_adapters
                adapter.down_proj.bias.data = self.down_bias_sum[layer_idx][-1] / num_adapters
                adapter.up_proj.weight.data = self.up_weight_sum[layer_idx][-1] / num_adapters
                adapter.up_proj.bias.data = self.up_bias_sum[layer_idx][-1] / num_adapters   
            else:
                print(len(self.backbone.adapter_list))
                if len(self.backbone.adapter_list) == 0:
                    print(f"Layer {layer_idx}: 无历史Adapter参数，无法平均化")
                    continue  # 跳过该层，保留原始参数

                sum_down_w = torch.zeros_like(adapter.down_proj.weight.data)
                sum_down_b = torch.zeros_like(adapter.down_proj.bias.data)
                sum_up_w = torch.zeros_like(adapter.up_proj.weight.data)
                sum_up_b = torch.zeros_like(adapter.up_proj.bias.data)
                valid_count = 0

                for task_id in range(len(self.backbone.adapter_list)):
                    task_adapters = self.backbone.adapter_list[task_id]
                    if layer_idx >= len(task_adapters):
                        continue  # 该任务没有该层适配器
                    task_adapter = task_adapters[layer_idx]
                    if isinstance(task_adapter, Adapter):
                        # 累加参数
                        sum_down_w += task_adapter.down_proj.weight.data
                        sum_down_b += task_adapter.down_proj.bias.data
                        sum_up_w += task_adapter.up_proj.weight.data
                        sum_up_b += task_adapter.up_proj.bias.data
                        valid_count += 1
                    
                if valid_count == 0:
                    print(f"有效任务数为零，跳过")
                    print(f"Layer {layer_idx}: 所有任务均无有效Adapter参数")
                    continue
                else:
                    print(f"valid_count 不等于 0")
                avg_down_w = sum_down_w / valid_count
                avg_down_b = sum_down_b / valid_count
                avg_up_w = sum_up_w / valid_count
                avg_up_b = sum_up_b / valid_count

            if avg_down_w is not None:
                print(f"avg_down_w is not None")
                adapter.down_proj.weight.data.copy_(avg_down_w)
                adapter.down_proj.bias.data.copy_(avg_down_b)
                adapter.up_proj.weight.data.copy_(avg_up_w)
                adapter.up_proj.bias.data.copy_(avg_up_b)
                print(f"Layer {layer_idx}: 成功加载平均参数（来自{'累加和' if len(self.backbone.down_weight_sum[layer_idx])>0 else '动态计算'}）")
            else:
                print(f"avg_down_w is  None")



        res = dict()
        # 前向传播（使用任意adapter_id，因为参数已被覆盖）
        features = self.backbone(x, adapter_id=0, train=False)['features']        
        res['features'] = features
        res['logits'] = self.fc(features)['logits']   
    
        # 恢复原始参数
        for layer_idx in original_params:
            adapter = self.backbone.cur_adapter[layer_idx]
            adapter.down_proj.weight.data = original_params[layer_idx]['down_w']
            adapter.down_proj.bias.data = original_params[layer_idx]['down_b']
            adapter.up_proj.weight.data = original_params[layer_idx]['up_w']
            adapter.up_proj.bias.data = original_params[layer_idx]['up_b']
    
        return res

    def forward(self, x, adapter_id=-1, train=False, fc_only=False):
        res = self.backbone(x, adapter_id, train, fc_only)

        return res
