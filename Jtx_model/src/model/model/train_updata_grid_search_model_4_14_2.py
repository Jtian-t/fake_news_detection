import torch
import torch.nn as nn
import numpy as np
import os
import random
import logging
import csv
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, accuracy_score

# ===================== 导入当前论文对应的模型与数据加载器 =====================
from src.model.model.model_4_15_Codex import Model_Humiliation
from src.utils.weibo21_clip_dataloader import bert_data

# ===================== 【重中之重】修复中文显示警告 - 新增核心配置 =====================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 用Windows自带中文字体，必带无需安装
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题
plt.rcParams['font.family'] = 'sans-serif'
sns.set(font='SimHei')  # seaborn同步配置中文字体


# ===================== 全局种子设置函数 =====================
def set_global_seed(seed=2025):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['PYTHONHASHSEED'] = str(seed)


# ===================== 新增：日志配置函数 - 保存每一次参数训练的完整日志 =====================
def setup_logger(log_dir, lr, wd,tempature):
    """为每个参数组合创建独立日志文件"""
    os.makedirs(log_dir, exist_ok=True)
    log_filename = f"train_log_lr_{lr}_wd_{wd}_tempature_{tempature}.log"
    log_path = os.path.join(log_dir, log_filename)

    # 配置日志格式
    logger = logging.getLogger(f"lr_{lr}_wd_{wd}_tempature_{tempature}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()  # 清空重复handler

    # 文件处理器+控制台处理器
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    console_handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def calculate_metrics(true_labels, pred_labels, pred_probs):
    metrics = {}
    metrics['accuracy'] = accuracy_score(true_labels, pred_labels)
    metrics['precision'] = precision_score(true_labels, pred_labels, zero_division=0)
    metrics['recall'] = recall_score(true_labels, pred_labels, zero_division=0)
    metrics['f1'] = f1_score(true_labels, pred_labels, zero_division=0)
    try:
        metrics['auc'] = roc_auc_score(true_labels, pred_probs)
    except ValueError:
        metrics['auc'] = 0.0
    return metrics


def validate_model(model, val_loader, device='cuda', logger=None):
    model.eval()
    all_true_labels = []
    all_pred_labels = []
    all_pred_probs = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="验证中", leave=False)
        for batch in pbar:
            token_ids, masks, labels, category, ordered_image, clip_image, clip_text, clip_humiliation = batch

            inputs = {
                'content': token_ids,
                'content_masks': masks,
                'image': ordered_image,
                'clip_image': clip_image,
                'clip_text': clip_text,
                'clip_humiliation': clip_humiliation
            }
            for key in inputs:
                inputs[key] = inputs[key].to(device)
            is_train = False

            predictions = model(is_train=is_train, **inputs)

            preds_probs = torch.sigmoid(predictions).squeeze(-1)
            preds_label = (preds_probs > 0.5).float()

            all_true_labels.extend(labels.cpu().numpy())
            all_pred_labels.extend(preds_label.cpu().numpy())
            all_pred_probs.extend(preds_probs.cpu().numpy())

            batch_acc = (preds_label.cpu() == labels).float().mean().item()
            pbar.set_postfix({'val_acc': f"{batch_acc:.4f}"})

    metrics = calculate_metrics(np.array(all_true_labels), np.array(all_pred_labels), np.array(all_pred_probs))
    val_log = f"验证集指标 - 准确率: {metrics['accuracy']:.4f}, 精确率: {metrics['precision']:.4f}, 召回率: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}, AUC: {metrics['auc']:.4f}"
    print(val_log)
    if logger:
        logger.info(val_log)
    return metrics


def test_model(model, test_loader, device='cuda', desc="测试中", logger=None):
    model.eval()
    all_true_labels = []
    all_pred_labels = []
    all_pred_probs = []

    with torch.no_grad():
        pbar = tqdm(test_loader, desc=desc, leave=False)
        for batch in pbar:
            token_ids, masks, labels, category, ordered_image, clip_image, clip_text, clip_humiliation = batch

            inputs = {
                'content': token_ids,
                'content_masks': masks,
                'image': ordered_image,
                'clip_image': clip_image,
                'clip_text': clip_text,
                'clip_humiliation': clip_humiliation
            }
            for key in inputs:
                inputs[key] = inputs[key].to(device)
            is_train = False

            predictions = model(is_train=is_train, **inputs)

            preds_probs = torch.sigmoid(predictions).squeeze(-1)
            preds_label = (preds_probs > 0.5).float()

            all_true_labels.extend(labels.cpu().numpy())
            all_pred_labels.extend(preds_label.cpu().numpy())
            all_pred_probs.extend(preds_probs.cpu().numpy())

            batch_acc = (preds_label.cpu() == labels).float().mean().item()
            pbar.set_postfix({'test_acc': f"{batch_acc:.4f}"})

    metrics = calculate_metrics(np.array(all_true_labels), np.array(all_pred_labels), np.array(all_pred_probs))
    test_log = f"{desc[:-2]}指标 - 准确率: {metrics['accuracy']:.4f}, 精确率: {metrics['precision']:.4f}, 召回率: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}, AUC: {metrics['auc']:.4f}"
    print(test_log)
    if logger:
        logger.info(test_log)
    return metrics


def train_model(model, train_loader, val_loader, test_loader, epochs=10, lr=1e-4, weight_decay=1e-5,l_tempature=0.45, device='cuda',
                save_path='./best_model', logger=None):
    model.train()
    model.to(device)

    os.makedirs(save_path, exist_ok=True)
    best_val_f1 = -1.0
    best_val_auc = -1.0
    best_model_path = os.path.join(save_path, f'best_model_lr_{lr}_wd_{weight_decay}_tempature_{l_tempature}.pth')

    # AdamW优化器 效果优于Adam
    # optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,  # 6e-05（解析得到的正确值）
        weight_decay=weight_decay,  # 0.0002（解析得到的正确值）
        betas=(0.9, 0.999),  # 和pth解析的一致
        eps=1e-08  # 和pth解析的一致
    )
    criterion_cls = nn.BCEWithLogitsLoss()

    # 日志记录训练参数
    if logger:
        logger.info(f"===== 开始训练 | lr={lr} | weight_decay={weight_decay} |tempature={l_tempature}| epochs={epochs} =====")
        logger.info(f"模型保存路径: {save_path}")

    for epoch in range(epochs):
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        model.train()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [训练]", leave=False)
        for batch in pbar:
            token_ids, masks, labels, category, ordered_image, clip_image, clip_text, clip_humiliation = batch

            inputs = {
                'content': token_ids,
                'content_masks': masks,
                'label': labels.float(),
                'image': ordered_image,
                'clip_image': clip_image,
                'clip_text': clip_text,
                'clip_humiliation': clip_humiliation
            }
            for key in inputs:
                inputs[key] = inputs[key].to(device)
            is_train = True

            optimizer.zero_grad()
            predictions, pcl_loss = model(is_train=is_train, **inputs)

            cls_loss = criterion_cls(predictions.squeeze(-1), inputs['label'])
            total_batch_loss = cls_loss + pcl_loss

            total_batch_loss.backward()
            optimizer.step()

            preds = torch.sigmoid(predictions).squeeze(-1)
            preds_label = (preds > 0.5).float()
            correct = (preds_label == inputs['label']).sum().item()

            total_loss += total_batch_loss.item()
            total_correct += correct
            total_samples += inputs['label'].size(0)

            pbar.set_postfix({
                'batch_loss': f"{total_batch_loss.item():.4f}",
                'train_acc': f"{(total_correct / total_samples):.4f}"
            })

        avg_train_loss = total_loss / len(train_loader)
        train_acc = total_correct / total_samples
        train_log = f"【Epoch {epoch + 1} 训练完成】 平均损失: {avg_train_loss:.4f}, 训练准确率: {train_acc:.4f}"
        print(train_log)
        if logger:
            logger.info(train_log)

        # 仅用验证集选择模型；测试集只在训练结束后评估一次。
        val_metrics = validate_model(model, val_loader, device, logger)

        if (val_metrics['f1'] > best_val_f1) or (
            val_metrics['f1'] == best_val_f1 and val_metrics['auc'] > best_val_auc
        ):
            best_val_f1 = val_metrics['f1']
            best_val_auc = val_metrics['auc']
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_f1': best_val_f1,
                'best_val_auc': best_val_auc,
                'train_acc': train_acc,
                'val_metrics': val_metrics,
                'lr': lr,
                'weight_decay': weight_decay,
                'tempature':l_tempature
            }, best_model_path)
            save_log = f"✅ 保存该参数最优模型！验证集F1提升至: {best_val_f1:.4f}, 验证集AUC: {best_val_auc:.4f} | 模型路径: {best_model_path}"
            print(save_log)
            if logger:
                logger.info(save_log)

    end_log = f"\n===== 训练完成 | 该参数最优验证集F1: {best_val_f1:.4f}, AUC: {best_val_auc:.4f} | 模型路径: {best_model_path} ====="
    print(end_log)
    if logger:
        logger.info(end_log)
    return model, best_model_path, best_val_f1


# ===================== 最终测试函数（无修改+日志适配） =====================
def final_test(best_model_path, model, test_loader, device='cuda', logger=None):
    print(f"\n==================== 开始加载最优模型执行最终测试 ====================")
    if logger:
        logger.info(f"\n==================== 开始加载最优模型执行最终测试 ====================")
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    final_metrics = test_model(model, test_loader, device, desc="最终测试中", logger=logger)

    final_log = "=" * 60 + "\n🏆 最终测试集【权威】完整指标 🏆\n" + "=" * 60
    final_log += f"\n准确率(ACC)        : {final_metrics['accuracy']:.4f}"
    final_log += f"\n精确率(Precision)  : {final_metrics['precision']:.4f}"
    final_log += f"\n召回率(Recall)     : {final_metrics['recall']:.4f}"
    final_log += f"\nF1分数(F1-Score)   : {final_metrics['f1']:.4f}"
    final_log += f"\n曲线下面积(AUC)    : {final_metrics['auc']:.4f}"
    final_log += f"\n选模验证集F1      : {checkpoint['best_val_f1']:.4f}"
    final_log += f"\n选模验证集AUC     : {checkpoint['best_val_auc']:.4f}"
    final_log += f"\n最优模型对应轮次  : {checkpoint['epoch']} Epoch"
    final_log += "\n" + "=" * 60
    print(final_log)
    if logger:
        logger.info(final_log)
    return final_metrics


# ===================== 网格搜索主函数 【核心修改区 - 只保留1个全局最优权重】 =====================
def grid_search_params(train_loader, val_loader, test_loader, param_grid, epochs=40, device='cuda',
                       root_save_path='./grid_search_result'):
    """
    网格搜索最优lr和weight_decay --- 核心修改：全网格搜索仅保留1个全局最优权重文件，自动删除其他冗余权重
    :param param_grid: 参数字典 {"lr": [...], "weight_decay": [...]}
    :return: 最优参数+所有结果
    """
    # 创建根目录：保存日志、模型、结果csv、可视化图
    log_dir = os.path.join(root_save_path, "train_logs")
    model_dir = os.path.join(root_save_path, "best_models")
    result_csv_path = os.path.join(root_save_path, "grid_search_results.csv")
    # ========== 修改1：定义【全局唯一最优模型路径】，固定命名，全程只保存这一个 ==========
    global_best_model_path = os.path.join(model_dir, "global_best_model.pth")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # 初始化结果记录
    all_results = []
    best_params = None
    best_val_f1 = -1.0

    # 写入csv表头
    with open(result_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["lr", "weight_decay", "tempature", "best_val_f1", "best_val_auc", "best_epoch"])

    # 遍历所有参数组合
    lr_list = param_grid["lr"]
    wd_list = param_grid["weight_decay"]
    tempature_list=param_grid['tempature']
    total_combinations = len(lr_list) * len(wd_list)*len(tempature_list)
    print(f"\n===== 开始网格搜索 | 共 {total_combinations} 组参数组合 | 仅保留全局最优权重文件 =====")

    for idx, lr in enumerate(lr_list):
        for wd in wd_list:
            for l_tempature in tempature_list:
                print(
                    f"\n\n{'=' * 80}\n【参数组合 {idx * len(wd_list) + 1}/{total_combinations}】 lr={lr}, weight_decay={wd}\n{'=' * 80}")
                # 1. 重新初始化模型+固定种子（关键：保证参数独立训练，无权重污染）
                set_global_seed(seed=42)
                model = Model_Humiliation(emb_dim=320, mlp_dms=[512], tempature=l_tempature,
                bert = "../pretrained_model/chinese_roberta_wwm_base_ext_pytorch")

                # 2. 配置日志
                logger = setup_logger(log_dir, lr, wd,l_tempature)

                # 3. 训练+验证+测试
                trained_model, cur_param_model_path, cur_best_val_f1 = train_model(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    test_loader=test_loader,
                    epochs=epochs,
                    lr=lr,
                    weight_decay=wd,
                    l_tempature=l_tempature,
                    device=device,
                    save_path=model_dir,
                    logger=logger
                )

                # 4. 记录验证集选模结果；测试集不在网格搜索中使用。
                checkpoint = torch.load(cur_param_model_path, map_location=device)
                best_epoch = checkpoint['epoch']
                cur_best_val_auc = checkpoint['best_val_auc']
                all_results.append({
                    "lr": lr,
                    "wd": wd,
                    'tempature':l_tempature,
                    "val_f1": cur_best_val_f1,
                    "val_auc": cur_best_val_auc,
                    "epoch": best_epoch,
                    "model_path": cur_param_model_path
                })

                # 5. 写入csv
                with open(result_csv_path, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([lr, wd, l_tempature, cur_best_val_f1, cur_best_val_auc, best_epoch])

                # ========== 核心逻辑：全局最优只由验证集F1选择，测试集不参与选模 ==========
                if cur_best_val_f1 > best_val_f1:
                    best_val_f1 = cur_best_val_f1
                    best_params = {"lr": lr, "weight_decay": wd,"tempature":l_tempature}
                    torch.save(checkpoint, global_best_model_path)
                    print(f"\n⭐️ 发现新的全局最优！覆盖保存全局最优模型: {global_best_model_path}")
                    print(f"⭐️ 新最优参数: lr={lr}, weight_decay={wd},tempature={l_tempature}, 验证集F1: {best_val_f1:.4f}\n")

                # ========== 修改3：无论是否最优，都删除当前参数的临时权重文件，只留全局最优 ==========
                if os.path.exists(cur_param_model_path):
                    os.remove(cur_param_model_path)
                    print(f"♻️  清理冗余文件：删除当前参数组合的临时权重 {cur_param_model_path}")



    # 网格搜索结束
    print(f"\n{'=' * 80}")
    print(f"✅ 网格搜索完成！全局最优参数: {best_params}, 最优验证集F1: {best_val_f1:.4f}")
    print(f"✅ 全网格搜索仅保留1个权重文件: {global_best_model_path}")
    print(f"所有训练日志保存至: {log_dir}")
    print(f"参数结果记录表保存至: {result_csv_path}")
    print(f"{'=' * 80}")

    if best_params is not None:
        final_logger = setup_logger(log_dir, best_params["lr"], best_params["weight_decay"], best_params["tempature"])
        final_model = Model_Humiliation(
            emb_dim=320,
            mlp_dms=[512],
            tempature=best_params["tempature"],
            bert="../pretrained_model/chinese_roberta_wwm_base_ext_pytorch",
        )
        final_metrics = final_test(global_best_model_path, final_model, test_loader, device, final_logger)
        final_result_path = os.path.join(root_save_path, "final_test_metrics.csv")
        with open(final_result_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["lr", "weight_decay", "tempature", "test_acc", "test_precision", "test_recall", "test_f1", "test_auc"])
            writer.writerow([
                best_params["lr"],
                best_params["weight_decay"],
                best_params["tempature"],
                final_metrics['accuracy'],
                final_metrics['precision'],
                final_metrics['recall'],
                final_metrics['f1'],
                final_metrics['auc'],
            ])
        print(f"最终测试指标保存至: {final_result_path}")

    return all_results, best_params, best_val_f1, result_csv_path


# # ===================== 绘制网格搜索结果可视化图（无修改） =====================
# def plot_grid_search_results(csv_path, save_path='./grid_search_result'):
#     """读取csv结果，绘制热力图+标注最优值"""
#     os.makedirs(save_path, exist_ok=True)
#     plot_path = os.path.join(save_path, "grid_search_heatmap.png")
#
#     # 读取csv数据
#     data = []
#     lr_list = []
#     wd_list = []
#     tempature_list =[]
#     acc_list = []
#     with open(csv_path, 'r', encoding='utf-8') as f:
#         reader = csv.reader(f)
#         next(reader)  # 跳过表头
#         for row in reader:
#             lr = float(row[0])
#             wd = float(row[1])
#             tempature=float(row[2])
#             acc = float(row[3])
#             lr_list.append(lr)
#             wd_list.append(wd)
#             tempature_list.append(tempature)
#             acc_list.append(acc)
#             data.append([lr, wd,tempature, acc])
#
#     # 转换为矩阵格式用于热力图
#     unique_lrs = sorted(list(set(lr_list)), reverse=True)
#     unique_wds = sorted(list(set(wd_list)))
#     unique_wds = sorted(list(set(tempature_list)))
#     acc_matrix = np.zeros((len(unique_lrs), len(unique_wds)))
#
#     for lr, wd,tempature, acc in data:
#         i = unique_lrs.index(lr)
#         j = unique_wds.index(wd)
#         acc_matrix[i, j] = acc
#
#     # 绘制热力图
#     plt.figure(figsize=(12, 9))
#     sns.heatmap(acc_matrix, annot=True, fmt='.4f', cmap='RdYlGn', cbar_kws={'label': '测试集准确率(ACC)'},
#                 xticklabels=[f"{x:.0e}" for x in unique_wds],
#                 yticklabels=[f"{x:.0e}" for x in unique_lrs])
#
#     # 标注最优值位置
#     max_acc = np.max(acc_matrix)
#     max_i, max_j = np.where(acc_matrix == max_acc)
#     plt.scatter(max_j[0] + 0.5, max_i[0] + 0.5, s=300, marker='*', c='red', edgecolors='black',
#                 label=f'全局最优值: {max_acc:.4f}', zorder=10)
#
#     plt.xlabel('权重衰减 (weight_decay)')
#     plt.ylabel('学习率 (lr)')
#     plt.title('学习率 & 权重衰减 网格搜索结果热力图 (90组参数)', fontsize=14, pad=20)
#     plt.legend(loc='lower right')
#     plt.tight_layout()
#     plt.savefig(plot_path, dpi=300, bbox_inches='tight')
#     plt.show()
#
#     print(f"\n✅ 可视化热力图已保存至: {plot_path}")


# ===================== 主函数入口 =====================
if __name__ == "__main__":
    # 设备初始化
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    set_global_seed(seed=42)

    # 初始化模型（网格搜索内会重新初始化，这里仅占位）
    model = Model_Humiliation(emb_dim=320, mlp_dms=[512],tempature=0.45,
                              bert="../pretrained_model/chinese_roberta_wwm_base_ext_pytorch")

    # 加载数据（完全沿用你的配置，无修改）
    category_dict = {
        "科技": 0, "军事": 1, "教育考试": 2, "灾难事故": 3, "政治": 4,
        "医药健康": 5, "财经商业": 6, "文体娱乐": 7, "社会生活": 8
    }
    loader = bert_data(
        max_len=197, batch_size=64, num_workers=0,
        vocab_file="../pretrained_model/chinese_roberta_wwm_base_ext_pytorch/vocab.txt",
        category_dict=category_dict
    )

    # 加载数据集
    train_loader = loader.load_data("../weibo21_humiliation/train_2_domain.xlsx", '../data_weibo21/train_loader.pkl',
                                    '../data_weibo21/train_clip_loader.pkl', shuffle=True)
    val_loader = loader.load_data("../weibo21_humiliation/val_2_domain.xlsx", '../data_weibo21/val_loader.pkl',
                                  '../data_weibo21/val_clip_loader.pkl', shuffle=False)
    test_loader = loader.load_data("../weibo21_humiliation/test_2_domain.xlsx", '../data_weibo21/test_loader.pkl',
                                   '../data_weibo21/test_clip_loader.pkl', shuffle=False)

    # ===================== 你的超参数网格（10个lr +9个wd =90组） =====================
    # param_grid = {
    #     "lr": [1e-5, 2e-5, 3e-5, 4e-5, 5e-5, 6e-5, 7e-5, 8e-5, 9e-5, 1e-4],  # 学习率候选值
    #     "weight_decay": [5e-5, 6e-5, 7e-5, 8e-5, 9e-5, 1e-4, 2e-4, 3e-4, 4e-4]  # 权重衰减候选值
    # }

    param_grid = {
        "lr": [ 6e-5, ],  # 学习率候选值
        "weight_decay": [1e-4, 2e-4] , # 权重衰减候选值
        # "tempature":[0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75]
        "tempature": [0.2,0.45,0.6]
    }

    # ===================== 执行网格搜索 =====================
    all_results, best_params, best_val_f1, csv_path = grid_search_params(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        param_grid=param_grid,
        epochs=20,
        device=device,
        root_save_path='./search_weibo21_model_4_15_Codex'
    )

