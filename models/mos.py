import logging
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils.inc_net import MOSNet
from models.base import BaseLearner
from utils.toolkit import tensor2numpy, target2onehot
from torch.distributions.multivariate_normal import MultivariateNormal
import copy
import time
import psutil

# tune the model at first session with vpt, and then conduct simple shot.
num_workers = 8

class Learner(BaseLearner):
    class PrototypeContrastiveLoss(nn.Module):
        def __init__(self, temp=0.1):
            super().__init__()
            self.temp = temp
            self.eps = 1e-8  # 防止除以零
    
        def forward(self, logits, features, targets, prototypes):
        
            # L2归一化特征和原型
            features_norm = F.normalize(features, p=2, dim=1)          # [B, D]
            prototypes_norm = F.normalize(prototypes, p=2, dim=1)       # [C, D]
            # 计算对比损失
            sim = torch.matmul(features_norm, prototypes_norm.T) / (self.temp + self.eps)  # [B, C]
            contrast_loss = F.cross_entropy(sim, targets)
        
            return contrast_loss

    class FocalLoss(nn.Module):
        def __init__(self, gamma=2, alpha=0.25, proto_weight=0.1):
            super().__init__()
            self.gamma = gamma
            self.alpha = alpha
            self.proto_weight = proto_weight

        def forward(self, logits, features, targets, prototypes):
            # 计算焦点损失
            ce_loss = F.cross_entropy(logits, targets, reduction='none')
            pt = torch.exp(-ce_loss)
            focal_loss = (self.alpha * (1 - pt) ** self.gamma * ce_loss).mean()
        
            # 计算原型距离正则项
            #class_prototypes = prototypes[targets]
            #proto_dist = F.mse_loss(features, class_prototypes)
        
            return focal_loss #+ self.proto_weight * proto_dist

    def __init__(self, args):
        super().__init__(args)
    
        self._network = MOSNet(args, True)
        self.cls_mean = dict()
        self.cls_cov = dict()
        self.cls2task = dict()

        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]
        self.ca_lr = args["ca_lr"]
        self.crct_epochs = args["crct_epochs"]
        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.min_lr = args["min_lr"] if args["min_lr"] is not None else 1e-8
        self.args = args
        self.ensemble = args["ensemble"]
        self.old_model = None  # 新增：保存旧模型

        for n, p in self._network.backbone.named_parameters():
            if 'adapter' not in n and 'head' not in n and 'vpt' not in n:
                p.requires_grad = False
        
        total_params = sum(p.numel() for p in self._network.backbone.parameters())
        logging.info(f'{total_params:,} model total parameters.')
        total_trainable_params = sum(p.numel() for p in self._network.backbone.parameters() if p.requires_grad)
        logging.info(f'{total_trainable_params:,} model training parameters.')

        # if some parameters are trainable, print the key name and corresponding parameter number
        if total_params != total_trainable_params:
            for name, param in self._network.backbone.named_parameters():
                if param.requires_grad:
                    logging.info("{}: {}".format(name, param.numel()))
    
    def replace_fc(self):       
        model = self._network.to(self._device)
        embedding_list = []
        label_list = []
        with torch.no_grad():
            for i, batch in enumerate(self.train_loader_for_protonet):
                (_,data, label) = batch
                data = data.to(self._device)
                label = label.to(self._device)
                embedding = model.forward_orig(data)['features']
                embedding_list.append(embedding.cpu())
                label_list.append(label.cpu())
        embedding_list = torch.cat(embedding_list, dim=0)
        label_list = torch.cat(label_list, dim=0)
        
        class_list = np.unique(self.train_dataset.labels)
        for class_index in class_list:
            data_index = (label_list == class_index).nonzero().squeeze(-1)
            embedding = embedding_list[data_index]
            proto = embedding.mean(0)
            self._network.fc.weight.data[class_index] = proto
        return model

    def after_task(self):
        self._known_classes = self._total_classes
        self._network.backbone.current_task += 1  # 更新任务计数器
        self._network.backbone.freeze()

    def incremental_train(self, data_manager):
        self._cur_task += 1
      
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        
        for i in range(self._known_classes, self._total_classes):
            self.cls2task[i] = self._cur_task
        
        self._network.update_fc(self._total_classes)
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))
        

        self.train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="train")
        self.data_manager = data_manager
        self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=num_workers)
        test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test" )
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers)
        
        train_dataset_for_protonet = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes),source="train", mode="test")
        self.train_loader_for_protonet = DataLoader(train_dataset_for_protonet, batch_size=self.batch_size, shuffle=True, num_workers=num_workers)

        if len(self._multiple_gpus) > 1:
            print('Multiple GPUs')
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
        
        self._train(self.train_loader, self.test_loader)
        self.replace_fc()
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module
        

    def _train(self, train_loader, test_loader):
        self._network.backbone.to(self._device)
        
        if self._cur_task == 0:  # 第一个任务
            current_epochs  =  self.args['tuned_epoch']
        else:
            current_epochs  =  self.args['inc_epoch']
        

        optimizer = self.get_optimizer(self._network.backbone)
        scheduler = self.get_scheduler(optimizer,current_epochs)
        
        self._init_train(train_loader, test_loader, optimizer, scheduler,current_epochs)
        self._network.backbone.adapter_update()

        self._compute_mean(self._network.backbone)
        if self._cur_task > 0:
            self.classifer_align(self._network.backbone)

    def get_optimizer(self, model):
        base_params = [p for name, p in model.named_parameters() if 'cur_adapter' in name and p.requires_grad]
        base_fc_params = [p for name, p in model.named_parameters() if 'cur_adapter' not in name and p.requires_grad]
        base_params = {'params': base_params, 'lr': self.init_lr, 'weight_decay': self.weight_decay}
        base_fc_params = {'params': base_fc_params, 'lr': self.init_lr *0.1, 'weight_decay': self.weight_decay}
        network_params = [base_params, base_fc_params]
        
        if self.args['optimizer'] == 'sgd':
            optimizer = optim.SGD(
                network_params, 
                momentum=0.9,
            )
        elif self.args['optimizer'] == 'adam':
            optimizer = optim.Adam(
                network_params,
            )
            
        elif self.args['optimizer'] == 'adamw':
            optimizer = optim.AdamW(
                network_params,
            )

        return optimizer
    
    def get_scheduler(self, optimizer,current_epochs):
        if self.args["scheduler"] == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max= current_epochs , eta_min=self.min_lr)
        elif self.args["scheduler"] == 'steplr':
            scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=self.args["init_milestones"], gamma=self.args["init_lr_decay"])
        elif self.args["scheduler"] == 'constant':
            scheduler = None

        return scheduler

        
    def _init_train(self, train_loader, test_loader, optimizer, scheduler,current_epochs):      
        prog_bar = tqdm(range(current_epochs ))
        for _, epoch in enumerate(prog_bar):
            self._network.backbone.train()

            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
            
                output = self._network(inputs, adapter_id=self._cur_task, train=True)
                logits = output["logits"][:, :self._total_classes]   
                logits[:, :self._known_classes] = float('-inf')    #将旧类别的 logits 设为负无穷，​强制模型仅预测新类别。

                loss = F.cross_entropy(logits, targets.long())
                loss += self.orth_loss(output['pre_logits'], targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # # using EMA method to merge adapters
                if self.args["adapter_momentum"] > 0:
                    self._network.backbone.adapter_merge()
                
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            if scheduler:
                scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                self._cur_task,
                epoch + 1,
                current_epochs,
                losses / len(train_loader),
                train_acc,
            )
            prog_bar.set_description(info)

        logging.info(info)


    def proto_distill_loss(new_prototypes, old_prototypes, old_class_indices):
        # 计算旧类原型的蒸馏损失
        old_protos_new = new_prototypes[old_class_indices]
        old_protos_old = old_prototypes[old_class_indices]
        return F.mse_loss(old_protos_new, old_protos_old)

    @torch.no_grad()
    def _compute_mean(self, model):
        model.eval()
        for class_idx in range(self._known_classes, self._total_classes):
            data, targets, idx_dataset = self.data_manager.get_dataset(
                np.arange(class_idx, class_idx + 1),
                source="train",
                mode="test",
                ret_data=True,
            )
            idx_loader = DataLoader(
                idx_dataset, batch_size=self.batch_size*3, shuffle=False, num_workers=4
            )
            
            vectors = []
            for _, _inputs, _targets in idx_loader:
                _vectors = model(_inputs.to(self._device), adapter_id=self._cur_task, train=True)["features"]
                vectors.append(_vectors)
            vectors = torch.cat(vectors, dim=0)

            if self.args["ca_storage_efficient_method"] == 'covariance':
                features_per_cls = vectors
                # print(features_per_cls.shape)
                self.cls_mean[class_idx] = features_per_cls.mean(dim=0).to(self._device)
                self.cls_cov[class_idx] = torch.cov(features_per_cls.T) + (torch.eye(self.cls_mean[class_idx].shape[-1]) * 1e-4).to(self._device)
            elif self.args["ca_storage_efficient_method"] == 'variance':
                features_per_cls = vectors
                # print(features_per_cls.shape)
                self.cls_mean[class_idx] = features_per_cls.mean(dim=0).to(self._device)
                self.cls_cov[class_idx] = torch.diag(torch.cov(features_per_cls.T) + (torch.eye(self.cls_mean[class_idx].shape[-1]) * 1e-4).to(self._device))
            elif self.args["ca_storage_efficient_method"] == 'multi-centroid':
                from sklearn.cluster import KMeans
                n_clusters = self.args["n_centroids"] # 10
                features_per_cls = vectors.cpu().numpy()
                kmeans = KMeans(n_clusters=n_clusters, n_init='auto')
                kmeans.fit(features_per_cls)
                cluster_lables = kmeans.labels_
                cluster_means = []
                cluster_vars = []
                for i in range(n_clusters):
                    cluster_data = features_per_cls[cluster_lables == i]
                    cluster_mean = torch.tensor(np.mean(cluster_data, axis=0), dtype=torch.float64).to(self._device)
                    cluster_var = torch.tensor(np.var(cluster_data, axis=0), dtype=torch.float64).to(self._device)
                    cluster_means.append(cluster_mean)
                    cluster_vars.append(cluster_var)
                
                self.cls_mean[class_idx] = cluster_means
                self.cls_cov[class_idx] = cluster_vars

    def classifer_align(self, model):
        model.train()
        
        run_epochs = self.crct_epochs
        param_list = [p for n, p in model.named_parameters() if p.requires_grad and 'adapter' not in n]
        network_params = [{'params': param_list, 'lr': self.ca_lr, 'weight_decay': self.weight_decay}]
        optimizer = optim.SGD(network_params, lr=self.ca_lr, momentum=0.9, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=run_epochs)

        prog_bar = tqdm(range(run_epochs))
        for epoch in prog_bar:

            sampled_data = []
            sampled_label = []
            num_sampled_pcls = self.batch_size * 5

            if self.args["ca_storage_efficient_method"] in ['covariance', 'variance']:
                for class_idx in range(self._total_classes):
                    mean = self.cls_mean[class_idx].to(self._device)
                    cov = self.cls_cov[class_idx].to(self._device)
                    if self.args["ca_storage_efficient_method"] == 'variance':
                        cov = torch.diag(cov)
                    m = MultivariateNormal(mean.float(), cov.float())
                    sampled_data_single = m.sample(sample_shape=(num_sampled_pcls,))
                    sampled_data.append(sampled_data_single)

                    sampled_label.extend([class_idx] * num_sampled_pcls)

            elif self.args["ca_storage_efficient_method"] == 'multi-centroid':
                for class_idx in range(self._total_classes):
                    for cluster in range(len(self.cls_mean[class_idx])):
                        mean = self.cls_mean[class_idx][cluster]
                        var = self.cls_cov[class_idx][cluster]
                        if var.mean() == 0:
                            continue
                        m = MultivariateNormal(mean.float(), (torch.diag(var) + 1e-4 * torch.eye(mean.shape[0]).to(mean.device)).float())
                        sampled_data_single = m.sample(sample_shape=(num_sampled_pcls,))
                        sampled_data.append(sampled_data_single)
                        sampled_label.extend([class_idx] * num_sampled_pcls)
            else:
                raise NotImplementedError


            sampled_data = torch.cat(sampled_data, dim=0).float().to(self._device)
            sampled_label = torch.tensor(sampled_label).long().to(self._device)
            if epoch == 0:
                print("sampled data shape: ", sampled_data.shape)

            inputs = sampled_data
            targets = sampled_label

            sf_indexes = torch.randperm(inputs.size(0))
            inputs = inputs[sf_indexes]
            targets = targets[sf_indexes]

            losses = 0.0
            correct, total = 0, 0
            for _iter in range(self._total_classes):
                inp = inputs[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                tgt = targets[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                outputs = model(inp, fc_only=True)
                logits = outputs['logits'][:, :self._total_classes]

                loss = F.cross_entropy(logits, tgt)
                
                _, preds = torch.max(logits, dim=1)
                
                correct += preds.eq(tgt.expand_as(preds)).cpu().sum()
                total += len(tgt)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss

            scheduler.step()
            ca_acc = np.round(tensor2numpy(correct) * 100 / total, decimals=2)
            info = "Task {}, Epoch {}/{} => Loss {:.3f}, CA_accy {:.2f}".format(
                self._cur_task,
                epoch + 1,
                self.crct_epochs,
                losses / self._total_classes,
                ca_acc,
            )
            prog_bar.set_description(info)
         
        logging.info(info)

    def orth_loss(self, features, targets):
        if self.cls_mean:
            # orth loss of this batch
            sample_mean = []
            for k, v in self.cls_mean.items():
                if isinstance(v, list):
                    sample_mean.extend(v)
                else:
                    sample_mean.append(v)
            sample_mean = torch.stack(sample_mean, dim=0).to(self._device, non_blocking=True)
            M = torch.cat([sample_mean, features], dim=0)
            sim = torch.matmul(M, M.t()) / 0.8
            loss = torch.nn.functional.cross_entropy(sim, torch.arange(0, sim.shape[0]).long().to(self._device))
            # print(loss)
            return self.args["reg"] * loss
            # return 0.1 * loss
        else:
            sim = torch.matmul(features, features.t()) / 0.8
            loss = torch.nn.functional.cross_entropy(sim, torch.arange(0, sim.shape[0]).long().to(self._device))
            return self.args["reg"] * loss
            # return 0.0



    def _eval_cnn(self, loader):
        import os, psutil, torch, time, numpy as np
        import torch.nn.functional as F

        print("in Learner - 开始推理性能监测")

        # 推理时间与显存统计
        inference_times = []
        adapter_switch_times = []
        memory_usages = []

        process = psutil.Process(os.getpid())

        self._network.eval()
        y_pred, y_true = [], []
        y_prob = []  # 存储预测概率
        image_paths = []  # 存储图像完整路径

        # 初始化阶段耗时与显存列表
        self.orig_times, self.adapter_times, self.refine_times = [], [], []
        self.allocated_list, self.reserved_list = [], []

        # 🔧 设置最多使用的 Adapter 数量
        MAX_ADAPTERS = 100

        with torch.no_grad():
            for _, (img_paths, inputs, targets) in enumerate(loader):
                batch_start_time = time.time()
                image_paths.extend(img_paths)
                inputs = inputs.to(self._device)

                # ----------- 记录初始内存状态 -----------
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(self._device)
                mem_before = process.memory_info().rss / 1024 / 1024  # MB

                # ======== 原始模型推理 ========
                orig_start_time = time.time()
                orig_logits = self._network.forward_global(inputs)["logits"][:, :self._total_classes]
                orig_inference_time = time.time() - orig_start_time

                orig_preds = torch.max(orig_logits, dim=1)[1].cpu().numpy()
                orig_idx = torch.tensor([self.cls2task[v] for v in orig_preds], device=self._device)

                # ======== Adapter特征提取 ========
                adapter_start_time = time.time()
                num_tasks_learned = min(self._cur_task + 1, MAX_ADAPTERS)  # 限制最多4个adapter
                all_features = torch.zeros(len(inputs), num_tasks_learned, self._network.backbone.out_dim, device=self._device)

                for t_id in range(num_tasks_learned):
                    t_features = self._network.backbone(inputs, adapter_id=t_id, train=False)["features"]
                    all_features[:, t_id, :] = t_features

                adapter_time = time.time() - adapter_start_time

                # ======== 自优化推理 ========
                refine_start = time.time()
                final_logits = []
                for x_id in range(len(inputs)):
                    loop_num = 0
                    prev_adapter_idx = orig_idx[x_id].item()
                    MAX_ITER = min(num_tasks_learned, MAX_ADAPTERS)  # 限制最多4次循环
                    logits_sum = orig_logits[x_id].unsqueeze(0)
                    while loop_num < MAX_ITER:
                        loop_num += 1
                        # ⚙️ 若预测的 adapter 超出范围则截断
                        cur_adapter = min(prev_adapter_idx, num_tasks_learned - 1)
                        cur_feature = all_features[x_id, cur_adapter].unsqueeze(0)
                        cur_logits = self._network.backbone(cur_feature, fc_only=True)["logits"][:, :self._total_classes]
                        logits_sum += cur_logits
                        cur_pred = torch.max(cur_logits, dim=1)[1].cpu().numpy()
                        cur_adapter_idx = torch.tensor([self.cls2task[v] for v in cur_pred], device=self._device)[0]
                        prev_adapter_idx = int(cur_adapter_idx)
                    final_logits.append(logits_sum)

                final_logits = torch.cat(final_logits, dim=0).to(self._device)
                refine_time = time.time() - refine_start
                outputs = F.softmax(final_logits, dim=1) if self.ensemble else final_logits

                # ======== 推理结束 ========
                batch_total_time = time.time() - batch_start_time
                inference_times.append(batch_total_time)
                adapter_switch_times.append(adapter_time)

                # ----------- 显存监测 -----------
                if torch.cuda.is_available():
                    allocated = torch.cuda.memory_allocated(self._device) / 1024 / 1024
                    reserved = torch.cuda.memory_reserved(self._device) / 1024 / 1024
                    print(f"Batch推理时间: {batch_total_time:.3f}s | "
                          f"原始模型: {orig_inference_time:.3f}s | Adapter特征: {adapter_time:.3f}s | "
                          f"自优化: {refine_time:.3f}s | "
                          f"显存占用: 已分配 {allocated:.2f} MB, 已保留 {reserved:.2f} MB")
                    memory_usages.append(allocated)
                else:
                    mem_after = process.memory_info().rss / 1024 / 1024
                    print(f"Batch推理时间: {batch_total_time:.3f}s | "
                          f"原始模型: {orig_inference_time:.3f}s | Adapter特征: {adapter_time:.3f}s | "
                          f"自优化: {refine_time:.3f}s | "
                          f"CPU内存: {mem_after:.2f} MB")
                    memory_usages.append(mem_after)

                # ✅ 记录各阶段的耗时与显存
                self.orig_times.append(orig_inference_time)
                self.adapter_times.append(adapter_time)
                self.refine_times.append(refine_time)
                if torch.cuda.is_available():
                    self.allocated_list.append(allocated)
                    self.reserved_list.append(reserved)
                else:
                    self.allocated_list.append(mem_after)
                    self.reserved_list.append(mem_after)

                # 预测Top-K标签
                predicts = torch.topk(outputs, k=self.topk, dim=1, largest=True, sorted=True)[1]
                y_pred.append(predicts.cpu().numpy())
                y_true.append(targets.cpu().numpy())
                y_prob.append(outputs.cpu().numpy())

        # === 汇总性能指标 ===
        metrics = {
            "Batch推理时间(s)": inference_times,
            "原始模型时间(s)": self.orig_times,
            "Adapter特征时间(s)": self.adapter_times,
            "自优化时间(s)": self.refine_times,
            "显存分配(MB)": self.allocated_list,
            "显存保留(MB)": self.reserved_list,
        }

        def safe_stat(arr):
            if len(arr) == 0:
                return (0, 0, 0, 0)
            arr = np.array(arr)
            return (np.mean(arr), np.var(arr), np.min(arr), np.max(arr))

        print("\n📊 推理性能统计：")
        print("----------------------------------------------")
        print(f"{'指标':<20}{'平均值':>10}{'方差':>10}{'最小值':>10}{'最大值':>10}")
        print("----------------------------------------------")
        for key, arr in metrics.items():
            mean, var, minv, maxv = safe_stat(arr)
            print(f"{key:<20}{mean:>10.3f}{var:>10.3f}{minv:>10.3f}{maxv:>10.3f}")
        print("----------------------------------------------\n")

        # 汇总整体平均
        avg_infer_time = np.mean(inference_times)
        avg_mem_usage = np.mean(self.allocated_list) if len(self.allocated_list) > 0 else 0
        print(f"⚙️ 平均推理时间: {avg_infer_time:.3f}s/batch | 平均显存占用: {avg_mem_usage:.2f}MB")

        # 保存性能指标
        self.inference_stats = {
            "avg_time_per_batch": avg_infer_time,
            "avg_mem_MB": avg_mem_usage,
            "total_batches": len(inference_times)
        }

        return np.concatenate(y_pred), np.concatenate(y_true), np.concatenate(y_prob), image_paths



    def _eval_cnn_000(self, loader):
        import os, psutil, torch, time, numpy as np
        import torch.nn.functional as F

        print("in Learner - 开始推理性能监测")

        # 推理时间与显存统计
        inference_times = []
        adapter_switch_times = []
        memory_usages = []

        process = psutil.Process(os.getpid())

        self._network.eval()
        y_pred, y_true = [], []
        y_prob = []  # 存储预测概率
        image_paths = []  # 存储图像完整路径

        # 初始化阶段耗时与显存列表
        self.orig_times, self.adapter_times, self.refine_times = [], [], []
        self.allocated_list, self.reserved_list = [], []

        with torch.no_grad():
            for _, (img_paths, inputs, targets) in enumerate(loader):
                batch_start_time = time.time()
                image_paths.extend(img_paths)
                inputs = inputs.to(self._device)

                # ----------- 记录初始内存状态 -----------
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(self._device)
                mem_before = process.memory_info().rss / 1024 / 1024  # MB

                # ======== 原始模型推理 ========
                orig_start_time = time.time()
                orig_logits = self._network.forward_global(inputs)["logits"][:, :self._total_classes]
                orig_inference_time = time.time() - orig_start_time

                orig_preds = torch.max(orig_logits, dim=1)[1].cpu().numpy()
                orig_idx = torch.tensor([self.cls2task[v] for v in orig_preds], device=self._device)

                # ======== Adapter特征提取 ========
                adapter_start_time = time.time()
                all_features = torch.zeros(len(inputs), self._cur_task + 1, self._network.backbone.out_dim, device=self._device)
                for t_id in range(self._cur_task + 1):
                    t_features = self._network.backbone(inputs, adapter_id=t_id, train=False)["features"]
                    all_features[:, t_id, :] = t_features
                adapter_time = time.time() - adapter_start_time

                # ======== 自优化推理 ========
                refine_start = time.time()
                final_logits = []
                num_tasks_learned = self._cur_task + 1
                for x_id in range(len(inputs)):
                    loop_num = 0
                    prev_adapter_idx = orig_idx[x_id]
                    MAX_ITER = num_tasks_learned
                    logits_sum = orig_logits[x_id].unsqueeze(0)
                    while loop_num < MAX_ITER:
                        loop_num += 1
                        cur_feature = all_features[x_id, prev_adapter_idx].unsqueeze(0)
                        cur_logits = self._network.backbone(cur_feature, fc_only=True)["logits"][:, :self._total_classes]
                        logits_sum += cur_logits
                        cur_pred = torch.max(cur_logits, dim=1)[1].cpu().numpy()
                        cur_adapter_idx = torch.tensor([self.cls2task[v] for v in cur_pred], device=self._device)[0]
                        prev_adapter_idx = cur_adapter_idx
                    final_logits.append(logits_sum)
                final_logits = torch.cat(final_logits, dim=0).to(self._device)
                refine_time = time.time() - refine_start
                outputs = F.softmax(final_logits, dim=1) if self.ensemble else final_logits
                # ======== 推理结束 ========
                batch_total_time = time.time() - batch_start_time
                inference_times.append(batch_total_time)
                adapter_switch_times.append(adapter_time)

                # ----------- 显存监测 -----------
                if torch.cuda.is_available():
                    allocated = torch.cuda.memory_allocated(self._device) / 1024 / 1024
                    reserved = torch.cuda.memory_reserved(self._device) / 1024 / 1024
                    print(f"Batch推理时间: {batch_total_time:.3f}s | "
                        f"原始模型: {orig_inference_time:.3f}s | Adapter特征: {adapter_time:.3f}s | "
                        f"自优化: {refine_time:.3f}s | "
                        f"显存占用: 已分配 {allocated:.2f} MB, 已保留 {reserved:.2f} MB")
                    memory_usages.append(allocated)
                else:
                    mem_after = process.memory_info().rss / 1024 / 1024
                    print(f"Batch推理时间: {batch_total_time:.3f}s | "
                        f"原始模型: {orig_inference_time:.3f}s | Adapter特征: {adapter_time:.3f}s | "
                        f"自优化: {refine_time:.3f}s | "
                        f"CPU内存: {mem_after:.2f} MB")
                    memory_usages.append(mem_after)

                # ✅ 记录每个阶段的耗时与显存指标
                self.orig_times.append(orig_inference_time)
                self.adapter_times.append(adapter_time)
                self.refine_times.append(refine_time)
                if torch.cuda.is_available():
                    self.allocated_list.append(allocated)
                    self.reserved_list.append(reserved)
                else:
                    self.allocated_list.append(mem_after)
                    self.reserved_list.append(mem_after)

                # 预测Top-K标签
                predicts = torch.topk(outputs, k=self.topk, dim=1, largest=True, sorted=True)[1]
                y_pred.append(predicts.cpu().numpy())
                y_true.append(targets.cpu().numpy())
                y_prob.append(outputs.cpu().numpy())

        # === 汇总性能指标 ===
        metrics = {
            "Batch推理时间(s)": inference_times,
            "原始模型时间(s)": self.orig_times,
            "Adapter特征时间(s)": self.adapter_times,
            "自优化时间(s)": self.refine_times,
            "显存分配(MB)": self.allocated_list,
            "显存保留(MB)": self.reserved_list,
        }

        def safe_stat(arr):
            if len(arr) == 0:
                return (0, 0, 0, 0)
            arr = np.array(arr)
            return (np.mean(arr), np.var(arr), np.min(arr), np.max(arr))

        print("\n📊 推理性能统计：")
        print("----------------------------------------------")
        print(f"{'指标':<20}{'平均值':>10}{'方差':>10}{'最小值':>10}{'最大值':>10}")
        print("----------------------------------------------")
        for key, arr in metrics.items():
            mean, var, minv, maxv = safe_stat(arr)
            print(f"{key:<20}{mean:>10.3f}{var:>10.3f}{minv:>10.3f}{maxv:>10.3f}")
        print("----------------------------------------------\n")

        # 汇总整体平均
        avg_infer_time = np.mean(inference_times)
        avg_mem_usage = np.mean(self.allocated_list) if len(self.allocated_list) > 0 else 0
        print(f"⚙️ 平均推理时间: {avg_infer_time:.3f}s/batch | 平均显存占用: {avg_mem_usage:.2f}MB")

        # 保存性能指标以便上层记录
        self.inference_stats = {
            "avg_time_per_batch": avg_infer_time,
            "avg_mem_MB": avg_mem_usage,
            "total_batches": len(inference_times)
        }

        return np.concatenate(y_pred), np.concatenate(y_true), np.concatenate(y_prob), image_paths



