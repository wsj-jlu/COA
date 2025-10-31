import os
import numpy as np
import torch


def count_parameters_per_module(model):
    module_params = {}
    for name, module in model.named_modules():
        params = sum(p.numel() for p in module.parameters() if p.requires_grad)
        if params > 0:
            module_params[name] = params
    return module_params

def count_parameters(model, trainable=False):
    if trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def tensor2numpy(x):
    return x.cpu().data.numpy() if x.is_cuda else x.data.numpy()


def target2onehot(targets, n_classes):
    onehot = torch.zeros(targets.shape[0], n_classes).to(targets.device)
    onehot.scatter_(dim=1, index=targets.long().view(-1, 1), value=1.0)
    return onehot


def makedirs(path):
    if not os.path.exists(path):
        os.makedirs(path)

'''
def accuracy(y_pred, y_true, nb_old, init_cls=10, increment=10):
    assert len(y_pred) == len(y_true), "Data length error."
    all_acc = {}
    all_acc["total"] = np.around(
        (y_pred == y_true).sum() * 100 / len(y_true), decimals=2
    )

    # Grouped accuracy, for initial classes
    idxes = np.where(
        np.logical_and(y_true >= 0, y_true < init_cls)
    )[0]
    label = "{}-{}".format(str(0).rjust(2, "0"), str(init_cls - 1).rjust(2, "0"))
    all_acc[label] = np.around((y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2)
    # for incremental classes
    for class_id in range(init_cls, np.max(y_true), increment):
        idxes = np.where(np.logical_and(y_true >= class_id, y_true < class_id + increment))[0]
        label = "{}-{}".format(str(class_id).rjust(2, "0"), str(class_id + increment - 1).rjust(2, "0"))
        all_acc[label] = np.around((y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2)

    # Old accuracy
    idxes = np.where(y_true < nb_old)[0]

    all_acc["old"] = (
        0
        if len(idxes) == 0
        else np.around(
            (y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2
        )
    )

    # New accuracy
    idxes = np.where(y_true >= nb_old)[0]
    all_acc["new"] = np.around(
        (y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2
    )

    return all_acc
'''


def accuracy(y_pred, y_true, nb_old,init_cls,increment=1):
    assert len(y_pred) == len(y_true), "预测和标签长度不一致"
    assert nb_old >= 0, "旧类别数量不能为负"
    
    
    all_acc = {}
    all_acc["total"] = np.around(
        (y_pred == y_true).sum() * 100 / len(y_true), decimals=2
    )

     ###代码修改记录！！！
    # ========== 新增：计算每个类别的准确率 ========== #
    unique_classes = np.unique(y_true)
    for cls in unique_classes:
        cls_mask = (y_true == cls)
        correct = (y_pred[cls_mask] == y_true[cls_mask]).sum()
        total = len(y_true[cls_mask])
        all_acc[f"class_{cls:02d}"] = np.around(correct * 100 / total, decimals=2) if total != 0 else 0.0
    # ============================================= #



    # 1. 初始类分组（0到init_cls-1）
    if init_cls > 0:
        start, end = 0, init_cls - 1
        idxes = np.where(np.logical_and(y_true >= start, y_true < end))[0]
        label = "{}-{}".format(str(start).rjust(2, '0'), str(end).rjust(2, '0'))
        all_acc[label] = np.around(
            (y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2
        ) if len(idxes) != 0 else 0.0

    
    # Grouped accuracy
    max_class = np.max(y_true)  # 新增：获取最大类别防止溢出 ###代码修改记录！！！
    for class_id in range(init_cls, max_class + 1, increment):  # 修改：遍历到 max_class,使用max_class + 1代替np.max(y_true)
        end = min(class_id + increment, max_class + 1)  # 新增：防止区间溢出
        idxes = np.where(
            np.logical_and(y_true >= class_id, y_true < end)  # 修改：使用 end 替代 class_id+increment
        )[0]
        label = "{}-{}".format(
            str(class_id).rjust(2, "0"), str(end - 1).rjust(2, "0")  # 修改：使用 end 替代 class_id+increment
        )
        all_acc[label] = np.around(
            (y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2
        ) if len(idxes) != 0 else 0.0 # 修改：添加除零保护

    # Old accuracy
    idxes = np.where(y_true < nb_old)[0]

    all_acc["old"] = (
        0
        if len(idxes) == 0
        else np.around(
            (y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2
        )
    )

    # New accuracy
    idxes = np.where(y_true >= nb_old)[0]

    all_acc["new"] = (
        0
        if len(idxes) == 0
        else np.around(
            (y_pred[idxes] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2
        )
    )


    return all_acc
def split_images_labels(imgs):
    # split trainset.imgs in ImageFolder
    images = []
    labels = []
    for item in imgs:
        images.append(item[0])
        labels.append(item[1])

    return np.array(images), np.array(labels)
