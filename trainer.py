import sys
import logging
import copy
import torch
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import count_parameters,count_parameters_per_module
import os
import numpy as np
import time
import pandas as pd
import time
import psutil
import torch
from thop import profile
from thop import clever_format
import json
import pandas as pd
from datetime import datetime


def train(args):
    seed_list = copy.deepcopy(args["seed"])
    device = copy.deepcopy(args["device"])

    for seed in seed_list:
        args["seed"] = seed
        args["device"] = device
        _train(args)




def _train(args):
    start_time_total = time.time()   # ⏱️ 总计时开始

    init_cls = 0 if args ["init_cls"] == args["increment"] else args["init_cls"]
    logs_name = "logs/{}/{}/{}/{}".format(args["model_name"],args["dataset"], init_cls, args['increment'])
    
    if not os.path.exists(logs_name):
        os.makedirs(logs_name)

    logfilename = "logs/{}/{}/{}/{}/{}_{}_{}".format(
        args["model_name"],
        args["dataset"],
        init_cls,
        args["increment"],
        args["prefix"],
        args["seed"],
        args["backbone_type"],
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename + ".log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    _set_random(args["seed"])
    _set_device(args)
    print_args(args)

    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args["init_cls"],
        args["increment"],
        args,
    )
    
    args["nb_classes"] = data_manager.nb_classes # update args
    args["nb_tasks"] = data_manager.nb_tasks
    model = factory.get_model(args["model_name"], args)

    # 用于存储 F1 和 precision-recall 的字典
    cnn_curve = {"top1": [], "top3": [], "f1_macro": [], "f1_weighted": [], "precision_macro": [], "recall_macro": []}
    nme_curve = {"top1": [], "top3": [], "f1_macro": [], "f1_weighted": [], "precision_macro": [], "recall_macro": []}

    cnn_matrix, nme_matrix = [], []

    # 初始化变量：存储最后一次任务的CNN预测结果
    last_cnn_prediction = None

    for task in range(data_manager.nb_tasks):

        logging.info("All params: {}".format(count_parameters(model._network)))
        # 可训练参数总数
        trainable_total = count_parameters(model._network, True)
        logging.info("Trainable params: {}".format(trainable_total))
        # 新增的逐层参数统计
        trainable_details = count_parameters_per_module(model._network)
        logging.info("Trainable parameters breakdown:")

        for name, params in trainable_details.items():
            logging.info(f"└─ {name}: {params} parameters")

        logging.info("Trainable params: {}".format(count_parameters(model._network, True)))
        
        model.incremental_train(data_manager)

        # 获取预测结果（含图像路径）
        cnn_accy, nme_accy = model.eval_task()

        # 更新最后一次预测结果：每次任务结束后覆盖，最终保留最后一次
        last_cnn_prediction = cnn_accy

        # 确保我们获取到了指标值
        cnn_f1_macro = cnn_accy.get("f1_macro", 0)
        cnn_f1_weighted = cnn_accy.get("f1_weighted", 0)
        cnn_precision_macro = cnn_accy.get("precision_macro", 0)
        cnn_recall_macro = cnn_accy.get("recall_macro", 0)

        model.after_task()

        # 训练结束后的性能测试
        logging.info("🚀 开始最终模型性能测试...")
    
        # 创建测试数据加载器用于性能测试
        from torch.utils.data import DataLoader
        test_dataset = data_manager.get_dataset(np.arange(0, data_manager.nb_classes), source='test', mode='test')
        performance_loader = DataLoader(test_dataset, batch_size=args["batch_size"], shuffle=False, num_workers=4)
    
        # 测量性能
        performance_stats = measure_inference_performance(
            model._network, 
            performance_loader, 
            args["device"][0] if isinstance(args["device"], list) else args["device"],
            num_batches=10  # 测试10个批次
        )
    
        # 记录性能结果
        log_performance_stats(performance_stats, logging)
    
        # 保存性能结果到文件
        save_performance_results(performance_stats, logfilename, args)


        
        if nme_accy is not None:
            # 获取 NME 指标
            nme_f1_macro = nme_accy.get("f1_macro", 0)
            nme_f1_weighted = nme_accy.get("f1_weighted", 0)
            nme_precision_macro = nme_accy.get("precision_macro", 0)
            nme_recall_macro = nme_accy.get("recall_macro", 0)
            
            logging.info("CNN: {}".format(cnn_accy["grouped"]))
            logging.info("NME: {}".format(nme_accy["grouped"]))
            
            # 记录 F1 和 precision-recall
            logging.info("CNN F1-macro: {:.4f}, F1-weighted: {:.4f}".format(cnn_f1_macro, cnn_f1_weighted))
            logging.info("CNN Precision-macro: {:.4f}, Recall-macro: {:.4f}".format(cnn_precision_macro, cnn_recall_macro))
            logging.info("NME F1-macro: {:.4f}, F1-weighted: {:.4f}".format(nme_f1_macro, nme_f1_weighted))
            logging.info("NME Precision-macro: {:.4f}, Recall-macro: {:.4f}".format(nme_precision_macro, nme_recall_macro))

            # 原有的矩阵和曲线更新
            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            nme_keys = [key for key in nme_accy["grouped"].keys() if '-' in key]
            nme_values = [nme_accy["grouped"][key] for key in nme_keys]
            nme_matrix.append(nme_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top3"].append(cnn_accy["top3"])
            
            # 存储 F1 和 precision-recall 曲线
            cnn_curve["f1_macro"].append(cnn_f1_macro)
            cnn_curve["f1_weighted"].append(cnn_f1_weighted)
            cnn_curve["precision_macro"].append(cnn_precision_macro)
            cnn_curve["recall_macro"].append(cnn_recall_macro)

            nme_curve["top1"].append(nme_accy["top1"])
            nme_curve["top3"].append(nme_accy["top3"])
            
            # 存储 NME 的 F1 和 precision-recall 曲线
            nme_curve["f1_macro"].append(nme_f1_macro)
            nme_curve["f1_weighted"].append(nme_f1_weighted)
            nme_curve["precision_macro"].append(nme_precision_macro)
            nme_curve["recall_macro"].append(nme_recall_macro)

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top3 curve: {}".format(cnn_curve["top3"]))
            logging.info("NME top1 curve: {}".format(nme_curve["top1"]))
            logging.info("NME top3 curve: {}\n".format(nme_curve["top3"]))
            
            # 新增：打印 F1 曲线
            logging.info("CNN F1-macro curve: {}".format(cnn_curve["f1_macro"]))
            logging.info("CNN Precision-macro curve: {}".format(cnn_curve["precision_macro"]))
            logging.info("CNN Recall-macro curve: {}".format(cnn_curve["recall_macro"]))
            logging.info("NME F1-macro curve: {}".format(nme_curve["f1_macro"]))
            logging.info("NME Precision-macro curve: {}".format(nme_curve["precision_macro"]))
            logging.info("NME Recall-macro curve: {}".format(nme_curve["recall_macro"]))

            # 计算平均值时添加安全检查
            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            print('Average Accuracy (NME):', sum(nme_curve["top1"])/len(nme_curve["top1"]))
            
            # 新增：打印平均 F1 和 precision-recall，添加安全检查
            if len(cnn_curve["f1_macro"]) > 0:
                print('Average F1-macro (CNN):', sum(cnn_curve["f1_macro"])/len(cnn_curve["f1_macro"]))
                print('Average Precision-macro (CNN):', sum(cnn_curve["precision_macro"])/len(cnn_curve["precision_macro"]))
                print('Average Recall-macro (CNN):', sum(cnn_curve["recall_macro"])/len(cnn_curve["recall_macro"]))
            else:
                print('Average F1-macro (CNN): N/A')
                print('Average Precision-macro (CNN): N/A')
                print('Average Recall-macro (CNN): N/A')
                
            if len(nme_curve["f1_macro"]) > 0:
                print('Average F1-macro (NME):', sum(nme_curve["f1_macro"])/len(nme_curve["f1_macro"]))
                print('Average Precision-macro (NME):', sum(nme_curve["precision_macro"])/len(nme_curve["precision_macro"]))
                print('Average Recall-macro (NME):', sum(nme_curve["recall_macro"])/len(nme_curve["recall_macro"]))
            else:
                print('Average F1-macro (NME): N/A')
                print('Average Precision-macro (NME): N/A')
                print('Average Recall-macro (NME): N/A')

            logging.info("Average Accuracy (CNN): {}".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
            logging.info("Average Accuracy (NME): {}".format(sum(nme_curve["top1"])/len(nme_curve["top1"])))
            
            # 新增：记录平均 F1 和 precision-recall
            if len(cnn_curve["f1_macro"]) > 0:
                logging.info("Average F1-macro (CNN): {}".format(sum(cnn_curve["f1_macro"])/len(cnn_curve["f1_macro"])))
                logging.info("Average Precision-macro (CNN): {}".format(sum(cnn_curve["precision_macro"])/len(cnn_curve["precision_macro"])))
                logging.info("Average Recall-macro (CNN): {}".format(sum(cnn_curve["recall_macro"])/len(cnn_curve["recall_macro"])))
            else:
                logging.info("Average F1-macro (CNN): N/A")
                logging.info("Average Precision-macro (CNN): N/A")
                logging.info("Average Recall-macro (CNN): N/A")
                
            if len(nme_curve["f1_macro"]) > 0:
                logging.info("Average F1-macro (NME): {}".format(sum(nme_curve["f1_macro"])/len(nme_curve["f1_macro"])))
                logging.info("Average Precision-macro (NME): {}".format(sum(nme_curve["precision_macro"])/len(nme_curve["precision_macro"])))
                logging.info("Average Recall-macro (NME): {}".format(sum(nme_curve["recall_macro"])/len(nme_curve["recall_macro"])))
            else:
                logging.info("Average F1-macro (NME): N/A")
                logging.info("Average Precision-macro (NME): N/A")
                logging.info("Average Recall-macro (NME): N/A")
        else:
            # 处理没有 NME 的情况
            logging.info("No NME accuracy.")
            logging.info("CNN: {}".format(cnn_accy["grouped"]))
            
            # 记录 F1 和 precision-recall
            logging.info("CNN F1-macro: {:.4f}, F1-weighted: {:.4f}".format(cnn_f1_macro, cnn_f1_weighted))
            logging.info("CNN Precision-macro: {:.4f}, Recall-macro: {:.4f}".format(cnn_precision_macro, cnn_recall_macro))

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top3"].append(cnn_accy["top3"])
            
            # 存储 F1 和 precision-recall 曲线
            cnn_curve["f1_macro"].append(cnn_f1_macro)
            cnn_curve["f1_weighted"].append(cnn_f1_weighted)
            cnn_curve["precision_macro"].append(cnn_precision_macro)
            cnn_curve["recall_macro"].append(cnn_recall_macro)

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top3 curve: {}\n".format(cnn_curve["top3"]))
            
            # 新增：打印 F1 曲线
            logging.info("CNN F1-macro curve: {}".format(cnn_curve["f1_macro"]))
            logging.info("CNN Precision-macro curve: {}".format(cnn_curve["precision_macro"]))
            logging.info("CNN Recall-macro curve: {}".format(cnn_curve["recall_macro"]))

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            
            # 新增：打印平均 F1 和 precision-recall，添加安全检查
            if len(cnn_curve["f1_macro"]) > 0:
                print('Average F1-macro (CNN):', sum(cnn_curve["f1_macro"])/len(cnn_curve["f1_macro"]))
                print('Average Precision-macro (CNN):', sum(cnn_curve["precision_macro"])/len(cnn_curve["precision_macro"]))
                print('Average Recall-macro (CNN):', sum(cnn_curve["recall_macro"])/len(cnn_curve["recall_macro"]))
            else:
                print('Average F1-macro (CNN): N/A')
                print('Average Precision-macro (CNN): N/A')
                print('Average Recall-macro (CNN): N/A')

            logging.info("Average Accuracy (CNN): {} \n".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
            
            # 新增：记录平均 F1 和 precision-recall
            if len(cnn_curve["f1_macro"]) > 0:
                logging.info("Average F1-macro (CNN): {}".format(sum(cnn_curve["f1_macro"])/len(cnn_curve["f1_macro"])))
                logging.info("Average Precision-macro (CNN): {}".format(sum(cnn_curve["precision_macro"])/len(cnn_curve["precision_macro"])))
                logging.info("Average Recall-macro (CNN): {}".format(sum(cnn_curve["recall_macro"])/len(cnn_curve["recall_macro"])))
            else:
                logging.info("Average F1-macro (CNN): N/A")
                logging.info("Average Precision-macro (CNN): N/A")
                logging.info("Average Recall-macro (CNN): N/A")

    # -------------------------- 核心修改：保存最后一次预测结果（用图像路径） --------------------------
    if last_cnn_prediction is not None:
        # 1. 关键：将 required_keys 中的 "image_names" 改为 "image_paths"（与 eval_task 对应）
        required_keys = ["image_paths", "true_labels", "pred_labels"]
        # 检查数据是否完整
        if all(key in last_cnn_prediction for key in required_keys):
            # 2. 提取数据：用 "image_paths" 键获取图像路径
            img_paths = last_cnn_prediction["image_paths"]
            true_lbls = last_cnn_prediction["true_labels"]
            pred_lbls = last_cnn_prediction["pred_labels"]

            # 定义保存路径：文件名加入 "paths" 标识，便于区分
            save_dir = os.path.dirname(logfilename)
            save_filename = f"final_prediction_paths_{args['prefix']}_{args['seed']}_{args['backbone_type']}.csv"
            save_path = os.path.join(save_dir, save_filename)

            # 调用保存函数（已在开头定义）
            save_prediction_to_csv(img_paths, true_lbls, pred_lbls, save_path)
            logging.info(f"✅ 最后一次预测结果（含图像路径）已保存至: {save_path}")
            print(f"✅ 最后一次预测结果（含图像路径）已保存至: {save_path}")
        else:
            # 数据缺失提醒：提示缺少的是 "image_paths"
            missing_keys = [k for k in required_keys if k not in last_cnn_prediction]
            logging.warning(f"❌ 无法保存预测结果：缺少关键数据 {missing_keys}")
            print(f"❌ 无法保存预测结果：缺少关键数据 {missing_keys}")
    else:
        logging.warning("❌ 未获取到任何CNN预测结果，无需保存")
        print("❌ 未获取到任何CNN预测结果，无需保存")
    # -------------------------------------------------------------------------------------

    end_time_total = time.time()
    total_duration = end_time_total - start_time_total
    total_h = total_duration // 3600
    total_m = (total_duration % 3600) // 60
    total_s = total_duration % 60
    logging.info(f"Total training time: {total_h:.0f}h {total_m:.0f}m {total_s:.0f}s ({total_duration:.2f} sec)")
    print(f"Total training time: {total_h:.0f}h {total_m:.0f}m {total_s:.0f}s ({total_duration:.2f} sec)")


    if len(cnn_matrix) > 0:
        np_acctable = np.zeros([task + 1, task + 1])
        for idxx, line in enumerate(cnn_matrix):
            idxy = len(line)
            np_acctable[idxx, :idxy] = np.array(line)
        np_acctable = np_acctable.T
        forgetting = np.mean((np.max(np_acctable, axis=1) - np_acctable[:, task])[:task])
        print('Accuracy Matrix (CNN):')
        print(np_acctable)
        logging.info('Forgetting (CNN): {}'.format(forgetting))
    
    if len(nme_matrix) > 0:
        np_acctable = np.zeros([task + 1, task + 1])
        for idxx, line in enumerate(nme_matrix):
            idxy = len(line)
            np_acctable[idxx, :idxy] = np.array(line)
        np_acctable = np_acctable.T
        forgetting = np.mean((np.max(np_acctable, axis=1) - np_acctable[:, task])[:task])
        print('Accuracy Matrix (NME):')
        print(np_acctable)
        logging.info('Forgetting (NME): {}'.format(forgetting))
    
    def save_model(model, save_path):
        """保存模型权重"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({
            "model_state_dict": model._network.state_dict(),
            "args": args,
        }, save_path)
    
    # 调用保存
    save_path = os.path.join(logs_name, "final_model.pth")
    save_model(model, save_path)



# 首先在 _train 函数外部或文件开头，补充 save_prediction_to_csv 函数定义
def save_prediction_to_csv(image_paths, true_labels, pred_labels, save_path):
    """
    保存图像路径、真实标签、预测标签到CSV文件
    Args:
        image_paths: 图像完整路径列表/数组
        true_labels: 真实标签列表/数组
        pred_labels: 预测标签列表/数组
        save_path: CSV文件保存路径
    """
    import pandas as pd
    import os

    # 确保保存目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 检查数据长度一致性（避免错位）
    if len(image_paths) != len(true_labels) or len(true_labels) != len(pred_labels):
        raise ValueError(
            f"数据长度不匹配！路径：{len(image_paths)}，真实标签：{len(true_labels)}，预测标签：{len(pred_labels)}"
        )

    # 整理数据为DataFrame
    prediction_data = {
        "image_path": image_paths,  # 列名明确为“图像路径”
        "true_label": true_labels,
        "pred_label": pred_labels
    }
    df = pd.DataFrame(prediction_data)

    # 保存CSV（无索引，UTF-8编码避免乱码）
    df.to_csv(save_path, index=False, encoding="utf-8")
    

def _train_0(args):

    start_time_total = time.time()   # ⏱️ 总计时开始

    init_cls = 0 if args ["init_cls"] == args["increment"] else args["init_cls"]
    logs_name = "logs/{}/{}/{}/{}".format(args["model_name"],args["dataset"], init_cls, args['increment'])
    
    if not os.path.exists(logs_name):
        os.makedirs(logs_name)

    logfilename = "logs/{}/{}/{}/{}/{}_{}_{}".format(
        args["model_name"],
        args["dataset"],
        init_cls,
        args["increment"],
        args["prefix"],
        args["seed"],
        args["backbone_type"],
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename + ".log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    _set_random(args["seed"])
    _set_device(args)
    print_args(args)

    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args["init_cls"],
        args["increment"],
        args,
    )
    
    args["nb_classes"] = data_manager.nb_classes # update args
    args["nb_tasks"] = data_manager.nb_tasks
    model = factory.get_model(args["model_name"], args)

    #cnn_curve, nme_curve = {"top1": [], "top3": []}, {"top1": [], "top3": []}

    # 新增：用于存储 F1 和 precision-recall 的字典
    cnn_curve = {"top1": [], "top3": [], "f1_macro": [], "f1_weighted": [], "precision_macro": [], "recall_macro": []}
    nme_curve = {"top1": [], "top3": [], "f1_macro": [], "f1_weighted": [], "precision_macro": [], "recall_macro": []}

    cnn_matrix, nme_matrix = [], []

    for task in range(data_manager.nb_tasks):

        logging.info("All params: {}".format(count_parameters(model._network)))
        # 可训练参数总数
        trainable_total = count_parameters(model._network, True)
        logging.info("Trainable params: {}".format(trainable_total))

        # 新增的逐层参数统计
        trainable_details = count_parameters_per_module(model._network)
        logging.info("Trainable parameters breakdown:")
        for name, params in trainable_details.items():
            logging.info(f"└─ {name}: {params} parameters")

        logging.info("Trainable params: {}".format(count_parameters(model._network, True)))
        
        model.incremental_train(data_manager)

        # 修改：获取预测概率
        cnn_accy, nme_accy = model.eval_task()


        # 确保我们获取到了指标值
        cnn_f1_macro = cnn_accy.get("f1_macro", 0)
        cnn_f1_weighted = cnn_accy.get("f1_weighted", 0)
        cnn_precision_macro = cnn_accy.get("precision_macro", 0)
        cnn_recall_macro = cnn_accy.get("recall_macro", 0)

        model.after_task()

        if nme_accy is not None:
            # 获取 NME 指标
            nme_f1_macro = nme_accy.get("f1_macro", 0)
            nme_f1_weighted = nme_accy.get("f1_weighted", 0)
            nme_precision_macro = nme_accy.get("precision_macro", 0)
            nme_recall_macro = nme_accy.get("recall_macro", 0)
            
            logging.info("CNN: {}".format(cnn_accy["grouped"]))
            logging.info("NME: {}".format(nme_accy["grouped"]))
            
            # 记录 F1 和 precision-recall
            logging.info("CNN F1-macro: {:.4f}, F1-weighted: {:.4f}".format(cnn_f1_macro, cnn_f1_weighted))
            logging.info("CNN Precision-macro: {:.4f}, Recall-macro: {:.4f}".format(cnn_precision_macro, cnn_recall_macro))
            logging.info("NME F1-macro: {:.4f}, F1-weighted: {:.4f}".format(nme_f1_macro, nme_f1_weighted))
            logging.info("NME Precision-macro: {:.4f}, Recall-macro: {:.4f}".format(nme_precision_macro, nme_recall_macro))

            # 原有的矩阵和曲线更新
            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            nme_keys = [key for key in nme_accy["grouped"].keys() if '-' in key]
            nme_values = [nme_accy["grouped"][key] for key in nme_keys]
            nme_matrix.append(nme_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top3"].append(cnn_accy["top3"])
            
            # 存储 F1 和 precision-recall 曲线
            cnn_curve["f1_macro"].append(cnn_f1_macro)
            cnn_curve["f1_weighted"].append(cnn_f1_weighted)
            cnn_curve["precision_macro"].append(cnn_precision_macro)
            cnn_curve["recall_macro"].append(cnn_recall_macro)

            nme_curve["top1"].append(nme_accy["top1"])
            nme_curve["top3"].append(nme_accy["top3"])
            
            # 存储 NME 的 F1 和 precision-recall 曲线
            nme_curve["f1_macro"].append(nme_f1_macro)
            nme_curve["f1_weighted"].append(nme_f1_weighted)
            nme_curve["precision_macro"].append(nme_precision_macro)
            nme_curve["recall_macro"].append(nme_recall_macro)

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top3 curve: {}".format(cnn_curve["top3"]))
            logging.info("NME top1 curve: {}".format(nme_curve["top1"]))
            logging.info("NME top3 curve: {}\n".format(nme_curve["top3"]))
            
            # 新增：打印 F1 曲线
            logging.info("CNN F1-macro curve: {}".format(cnn_curve["f1_macro"]))
            logging.info("CNN Precision-macro curve: {}".format(cnn_curve["precision_macro"]))
            logging.info("CNN Recall-macro curve: {}".format(cnn_curve["recall_macro"]))
            logging.info("NME F1-macro curve: {}".format(nme_curve["f1_macro"]))
            logging.info("NME Precision-macro curve: {}".format(nme_curve["precision_macro"]))
            logging.info("NME Recall-macro curve: {}".format(nme_curve["recall_macro"]))

            # 计算平均值时添加安全检查
            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            print('Average Accuracy (NME):', sum(nme_curve["top1"])/len(nme_curve["top1"]))
            
            # 新增：打印平均 F1 和 precision-recall，添加安全检查
            if len(cnn_curve["f1_macro"]) > 0:
                print('Average F1-macro (CNN):', sum(cnn_curve["f1_macro"])/len(cnn_curve["f1_macro"]))
                print('Average Precision-macro (CNN):', sum(cnn_curve["precision_macro"])/len(cnn_curve["precision_macro"]))
                print('Average Recall-macro (CNN):', sum(cnn_curve["recall_macro"])/len(cnn_curve["recall_macro"]))
            else:
                print('Average F1-macro (CNN): N/A')
                print('Average Precision-macro (CNN): N/A')
                print('Average Recall-macro (CNN): N/A')
                
            if len(nme_curve["f1_macro"]) > 0:
                print('Average F1-macro (NME):', sum(nme_curve["f1_macro"])/len(nme_curve["f1_macro"]))
                print('Average Precision-macro (NME):', sum(nme_curve["precision_macro"])/len(nme_curve["precision_macro"]))
                print('Average Recall-macro (NME):', sum(nme_curve["recall_macro"])/len(nme_curve["recall_macro"]))
            else:
                print('Average F1-macro (NME): N/A')
                print('Average Precision-macro (NME): N/A')
                print('Average Recall-macro (NME): N/A')

            logging.info("Average Accuracy (CNN): {}".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
            logging.info("Average Accuracy (NME): {}".format(sum(nme_curve["top1"])/len(nme_curve["top1"])))
            
            # 新增：记录平均 F1 和 precision-recall
            if len(cnn_curve["f1_macro"]) > 0:
                logging.info("Average F1-macro (CNN): {}".format(sum(cnn_curve["f1_macro"])/len(cnn_curve["f1_macro"])))
                logging.info("Average Precision-macro (CNN): {}".format(sum(cnn_curve["precision_macro"])/len(cnn_curve["precision_macro"])))
                logging.info("Average Recall-macro (CNN): {}".format(sum(cnn_curve["recall_macro"])/len(cnn_curve["recall_macro"])))
            else:
                logging.info("Average F1-macro (CNN): N/A")
                logging.info("Average Precision-macro (CNN): N/A")
                logging.info("Average Recall-macro (CNN): N/A")
                
            if len(nme_curve["f1_macro"]) > 0:
                logging.info("Average F1-macro (NME): {}".format(sum(nme_curve["f1_macro"])/len(nme_curve["f1_macro"])))
                logging.info("Average Precision-macro (NME): {}".format(sum(nme_curve["precision_macro"])/len(nme_curve["precision_macro"])))
                logging.info("Average Recall-macro (NME): {}".format(sum(nme_curve["recall_macro"])/len(nme_curve["recall_macro"])))
            else:
                logging.info("Average F1-macro (NME): N/A")
                logging.info("Average Precision-macro (NME): N/A")
                logging.info("Average Recall-macro (NME): N/A")
        else:
            # 处理没有 NME 的情况
            logging.info("No NME accuracy.")
            logging.info("CNN: {}".format(cnn_accy["grouped"]))
            
            # 记录 F1 和 precision-recall
            logging.info("CNN F1-macro: {:.4f}, F1-weighted: {:.4f}".format(cnn_f1_macro, cnn_f1_weighted))
            logging.info("CNN Precision-macro: {:.4f}, Recall-macro: {:.4f}".format(cnn_precision_macro, cnn_recall_macro))

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top3"].append(cnn_accy["top3"])
            
            # 存储 F1 和 precision-recall 曲线
            cnn_curve["f1_macro"].append(cnn_f1_macro)
            cnn_curve["f1_weighted"].append(cnn_f1_weighted)
            cnn_curve["precision_macro"].append(cnn_precision_macro)
            cnn_curve["recall_macro"].append(cnn_recall_macro)

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top3 curve: {}\n".format(cnn_curve["top3"]))
            
            # 新增：打印 F1 曲线
            logging.info("CNN F1-macro curve: {}".format(cnn_curve["f1_macro"]))
            logging.info("CNN Precision-macro curve: {}".format(cnn_curve["precision_macro"]))
            logging.info("CNN Recall-macro curve: {}".format(cnn_curve["recall_macro"]))

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            
            # 新增：打印平均 F1 和 precision-recall，添加安全检查
            if len(cnn_curve["f1_macro"]) > 0:
                print('Average F1-macro (CNN):', sum(cnn_curve["f1_macro"])/len(cnn_curve["f1_macro"]))
                print('Average Precision-macro (CNN):', sum(cnn_curve["precision_macro"])/len(cnn_curve["precision_macro"]))
                print('Average Recall-macro (CNN):', sum(cnn_curve["recall_macro"])/len(cnn_curve["recall_macro"]))
            else:
                print('Average F1-macro (CNN): N/A')
                print('Average Precision-macro (CNN): N/A')
                print('Average Recall-macro (CNN): N/A')

            logging.info("Average Accuracy (CNN): {} \n".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
            
            # 新增：记录平均 F1 和 precision-recall
            if len(cnn_curve["f1_macro"]) > 0:
                logging.info("Average F1-macro (CNN): {}".format(sum(cnn_curve["f1_macro"])/len(cnn_curve["f1_macro"])))
                logging.info("Average Precision-macro (CNN): {}".format(sum(cnn_curve["precision_macro"])/len(cnn_curve["precision_macro"])))
                logging.info("Average Recall-macro (CNN): {}".format(sum(cnn_curve["recall_macro"])/len(cnn_curve["recall_macro"])))
            else:
                logging.info("Average F1-macro (CNN): N/A")
                logging.info("Average Precision-macro (CNN): N/A")
                logging.info("Average Recall-macro (CNN): N/A")

    end_time_total = time.time()
    total_duration = end_time_total - start_time_total
    total_h = total_duration // 3600
    total_m = (total_duration % 3600) // 60
    total_s = total_duration % 60
    logging.info(f"Total training time: {total_h:.0f}h {total_m:.0f}m {total_s:.0f}s ({total_duration:.2f} sec)")
    print(f"Total training time: {total_h:.0f}h {total_m:.0f}m {total_s:.0f}s ({total_duration:.2f} sec)")

    
    if len(cnn_matrix) > 0:
        np_acctable = np.zeros([task + 1, task + 1])
        for idxx, line in enumerate(cnn_matrix):
            idxy = len(line)
            np_acctable[idxx, :idxy] = np.array(line)
        np_acctable = np_acctable.T
        forgetting = np.mean((np.max(np_acctable, axis=1) - np_acctable[:, task])[:task])
        print('Accuracy Matrix (CNN):')
        print(np_acctable)
        logging.info('Forgetting (CNN): {}'.format(forgetting))
    
    if len(nme_matrix) > 0:
        np_acctable = np.zeros([task + 1, task + 1])
        for idxx, line in enumerate(nme_matrix):
            idxy = len(line)
            np_acctable[idxx, :idxy] = np.array(line)
        np_acctable = np_acctable.T
        forgetting = np.mean((np.max(np_acctable, axis=1) - np_acctable[:, task])[:task])
        print('Accuracy Matrix (NME):')
        print(np_acctable)
        logging.info('Forgetting (NME): {}'.format(forgetting))





def _train_old(args):

    init_cls = 0 if args ["init_cls"] == args["increment"] else args["init_cls"]
    logs_name = "logs/{}/{}/{}/{}".format(args["model_name"],args["dataset"], init_cls, args['increment'])
    
    if not os.path.exists(logs_name):
        os.makedirs(logs_name)

    logfilename = "logs/{}/{}/{}/{}/{}_{}_{}".format(
        args["model_name"],
        args["dataset"],
        init_cls,
        args["increment"],
        args["prefix"],
        args["seed"],
        args["backbone_type"],
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename + ".log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    _set_random(args["seed"])
    _set_device(args)
    print_args(args)

    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args["init_cls"],
        args["increment"],
        args,
    )
    
    args["nb_classes"] = data_manager.nb_classes # update args
    args["nb_tasks"] = data_manager.nb_tasks
    model = factory.get_model(args["model_name"], args)

    cnn_curve, nme_curve = {"top1": [], "top3": []}, {"top1": [], "top3": []}
    cnn_matrix, nme_matrix = [], []

    for task in range(data_manager.nb_tasks):

        logging.info("All params: {}".format(count_parameters(model._network)))
        # 可训练参数总数
        trainable_total = count_parameters(model._network, True)
        logging.info("Trainable params: {}".format(trainable_total))

        # 新增的逐层参数统计
        trainable_details = count_parameters_per_module(model._network)
        logging.info("Trainable parameters breakdown:")
        for name, params in trainable_details.items():
            logging.info(f"└─ {name}: {params} parameters")

        logging.info("Trainable params: {}".format(count_parameters(model._network, True)))
        
        model.incremental_train(data_manager)
        cnn_accy, nme_accy = model.eval_task()
        model.after_task()

        if nme_accy is not None:
            logging.info("CNN: {}".format(cnn_accy["grouped"]))
            logging.info("NME: {}".format(nme_accy["grouped"]))

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            nme_keys = [key for key in nme_accy["grouped"].keys() if '-' in key]
            nme_values = [nme_accy["grouped"][key] for key in nme_keys]
            nme_matrix.append(nme_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top3"].append(cnn_accy["top3"])

            nme_curve["top1"].append(nme_accy["top1"])
            nme_curve["top3"].append(nme_accy["top3"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top3 curve: {}".format(cnn_curve["top3"]))
            logging.info("NME top1 curve: {}".format(nme_curve["top1"]))
            logging.info("NME top3 curve: {}\n".format(nme_curve["top3"]))

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            print('Average Accuracy (NME):', sum(nme_curve["top1"])/len(nme_curve["top1"]))

            logging.info("Average Accuracy (CNN): {}".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
            logging.info("Average Accuracy (NME): {}".format(sum(nme_curve["top1"])/len(nme_curve["top1"])))
        else:
            logging.info("No NME accuracy.")
            logging.info("CNN: {}".format(cnn_accy["grouped"]))

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top3"].append(cnn_accy["top3"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top3 curve: {}\n".format(cnn_curve["top3"]))

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            logging.info("Average Accuracy (CNN): {} \n".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))

    if len(cnn_matrix) > 0:
        np_acctable = np.zeros([task + 1, task + 1])
        for idxx, line in enumerate(cnn_matrix):
            idxy = len(line)
            np_acctable[idxx, :idxy] = np.array(line)
        np_acctable = np_acctable.T
        forgetting = np.mean((np.max(np_acctable, axis=1) - np_acctable[:, task])[:task])
        print('Accuracy Matrix (CNN):')
        print(np_acctable)
        logging.info('Forgetting (CNN): {}'.format(forgetting))
    
    if len(nme_matrix) > 0:
        np_acctable = np.zeros([task + 1, task + 1])
        for idxx, line in enumerate(nme_matrix):
            idxy = len(line)
            np_acctable[idxx, :idxy] = np.array(line)
        np_acctable = np_acctable.T
        forgetting = np.mean((np.max(np_acctable, axis=1) - np_acctable[:, task])[:task])
        print('Accuracy Matrix (NME):')
        print(np_acctable)
        logging.info('Forgetting (NME): {}'.format(forgetting))


def _set_device(args):
    device_type = args["device"]
    gpus = []

    for device in device_type:
        if device == -1:
            device = torch.device("cpu")
        else:
            device = torch.device("cuda:{}".format(device))

        gpus.append(device)

    args["device"] = gpus


def _set_random(seed=1):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_args(args):
    for key, value in args.items():
        logging.info("{}: {}".format(key, value))



def measure_inference_performance(model, dataloader, device, num_batches=10):
    """
    测量推理性能：内存消耗、延迟、FLOPs等
    """
    model.eval()
    
    # 内存统计
    process = psutil.Process()
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    # GPU显存统计
    if torch.cuda.is_available():
        initial_gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024  # MB
        torch.cuda.reset_peak_memory_stats()
    
    # 延迟统计
    latencies = []
    
    # FLOPs统计
    sample_input = None
    total_flops = 0
    total_params = 0
    
    print("🔍 开始推理性能测试...")
    
    with torch.no_grad():
        for batch_idx, (_, inputs, targets) in enumerate(dataloader):
            if batch_idx >= num_batches:
                break
                
            inputs = inputs.to(device)
            
            # 获取样本输入用于FLOPs计算（只做一次）
            if sample_input is None:
                sample_input = inputs[:1]  # 取一个样本
            
            # 测量推理延迟
            start_time = time.time()
            
            if hasattr(model, 'forward_global'):
                outputs = model.forward_global(inputs)
            else:
                outputs = model(inputs)
            
            # 同步GPU操作
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end_time = time.time()
            latency = (end_time - start_time) * 1000  # 转为毫秒
            latencies.append(latency)
            
            print(f"批次 {batch_idx + 1}/{num_batches} - 延迟: {latency:.2f}ms")
    
    # 计算FLOPs和参数数量
    if sample_input is not None:
        try:
            flops, params = profile(model, inputs=(sample_input,), verbose=False)
            total_flops = flops
            total_params = params
        except Exception as e:
            print(f"⚠️ FLOPs计算失败: {e}")
            total_flops = 0
            total_params = 0
    
    # 最终内存使用
    final_memory = process.memory_info().rss / 1024 / 1024  # MB
    memory_used = final_memory - initial_memory
    
    # GPU显存使用
    if torch.cuda.is_available():
        peak_gpu_memory = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
        final_gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024  # MB
    else:
        peak_gpu_memory = 0
        final_gpu_memory = 0
    
    # 统计结果
    performance_stats = {
        'avg_latency_ms': sum(latencies) / len(latencies) if latencies else 0,
        'min_latency_ms': min(latencies) if latencies else 0,
        'max_latency_ms': max(latencies) if latencies else 0,
        'latency_std_ms': torch.std(torch.tensor(latencies)).item() if latencies else 0,
        'throughput_imgs_per_sec': (len(inputs) * len(latencies)) / (sum(latencies) / 1000) if latencies else 0,
        'memory_used_mb': memory_used,
        'peak_gpu_memory_mb': peak_gpu_memory,
        'final_gpu_memory_mb': final_gpu_memory,
        'total_flops': total_flops,
        'total_params': total_params,
        'flops_formatted': clever_format([total_flops], "%.3f")[0] if total_flops else "N/A",
        'params_formatted': clever_format([total_params], "%.3f")[0] if total_params else "N/A",
        'batch_size': len(inputs),
        'num_batches_tested': len(latencies)
    }
    
    return performance_stats

def log_performance_stats(performance_stats, logger):
    """记录性能统计结果"""
    logger.info("🎯 推理性能统计结果:")
    logger.info(f"  平均延迟: {performance_stats['avg_latency_ms']:.2f} ms")
    logger.info(f"  最小延迟: {performance_stats['min_latency_ms']:.2f} ms")
    logger.info(f"  最大延迟: {performance_stats['max_latency_ms']:.2f} ms")
    logger.info(f"  延迟标准差: {performance_stats['latency_std_ms']:.2f} ms")
    logger.info(f"  吞吐量: {performance_stats['throughput_imgs_per_sec']:.2f} 图像/秒")
    logger.info(f"  CPU内存使用: {performance_stats['memory_used_mb']:.2f} MB")
    logger.info(f"  GPU峰值显存: {performance_stats['peak_gpu_memory_mb']:.2f} MB")
    logger.info(f"  GPU最终显存: {performance_stats['final_gpu_memory_mb']:.2f} MB")
    logger.info(f"  FLOPs: {performance_stats['flops_formatted']}")
    logger.info(f"  参数量: {performance_stats['params_formatted']}")
    logger.info(f"  批次大小: {performance_stats['batch_size']}")
    logger.info(f"  测试批次数量: {performance_stats['num_batches_tested']}")



def save_performance_results(performance_stats, logfilename, args):
    """保存性能结果到文件"""
    
    # 准备保存数据
    result_data = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model_name': args["model_name"],
        'dataset': args["dataset"],
        'backbone_type': args["backbone_type"],
        'total_classes': args.get("nb_classes", "N/A"),
        **performance_stats
    }
    
    # 保存为JSON
    result_dir = os.path.dirname(logfilename)
    json_path = os.path.join(result_dir, "performance_results.json")
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False)
    
    # 保存为CSV（便于后续分析）
    csv_path = os.path.join("logs", "performance_summary.csv")
    
    # 如果CSV文件不存在，创建并写入表头
    if not os.path.exists(csv_path):
        pd.DataFrame([result_data]).to_csv(csv_path, index=False, encoding='utf-8')
    else:
        # 追加数据
        existing_df = pd.read_csv(csv_path)
        new_df = pd.DataFrame([result_data])
        updated_df = pd.concat([existing_df, new_df], ignore_index=True)
        updated_df.to_csv(csv_path, index=False, encoding='utf-8')
    
    logging.info(f"💾 性能结果已保存至: {json_path}")
    logging.info(f"💾 性能汇总已保存至: {csv_path}")