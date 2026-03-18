# coding: UTF-8
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import metrics
import time
from utils import get_time_dif  # 这是一个计算时间差的自定义工具
from torch.optim import AdamW
from tqdm import tqdm          # 进度条工具

def loss_fn(outputs, labels):
    """定义损失函数：计算模型预测结果与标准答案的差距"""
    # CrossEntropyLoss 是多分类任务的标准选择
    return nn.CrossEntropyLoss()(outputs, labels)

def train(config, model, train_iter, dev_iter):
    """训练函数：带模型‘闭关修炼’"""
    start_time = time.time()
    
    # --- 难点 1：优化器配置 ---
    # 我们把模型参数分成两组：一组需要‘减肥’（权重衰减），一组不需要（如 Bias）
    param_optimizer = list(model.named_parameters())
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01 # 惩罚项，防止模型过拟合（想得太复杂）
        },
        {
            "params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0
        }]
    
    # 使用 AdamW 优化器，这是 BERT 官方推荐的‘学习方法’
    optimizer = AdamW(optimizer_grouped_parameters, lr=config.learning_rate)
    
    total_batch = 0          # 记录一共跑了多少个 batch
    dev_best_loss = float("inf") # 记录验证集上最好的成绩（loss越低越好）
    last_improve = 0         # 记录上次进步是什么时候
    flag = False             # 是否触发‘早停’（模型实在学不动了就停）
    
    model.train() # 【关键】切换到训练模式，允许参数更新，开启 Dropout
    
    for epoch in range(config.num_epochs):
        print("Epoch [{}/{}]".format(epoch + 1, config.num_epochs))
        
        # tqdm 会在终端显示进度条
        for i, (trains, labels) in enumerate(tqdm(train_iter)):
            outputs = model(trains)      # 1. 前向传播：模型出题做
            model.zero_grad()            # 2. 梯度清零：擦掉上次的错题本
            loss = loss_fn(outputs, labels) # 3. 计算误差：看看做错多少
            loss.backward()              # 4. 反向传播：寻找做错的原因（算梯度）
            optimizer.step()             # 5. 更新参数：改正错误，记住正确答案
            
            # --- 难点 2：中期考试 ---
            # 每 200 个 batch，我们就去验证集上考察一下模型，别让它‘学疯了’
            if total_batch % 200 == 0 and total_batch != 0:
                true = labels.data.cpu()
                predic = torch.max(outputs.data, 1)[1].cpu()
                train_acc = metrics.accuracy_score(true, predic) # 算训练集准确率
                
                # 调用下面的 evaluate 函数去‘模拟考’
                dev_acc, dev_loss = evaluate(config, model, dev_iter)
                
                # 如果这次‘模拟考’破纪录了（Loss 最低），就保存模型
                if dev_loss < dev_best_loss:
                    dev_best_loss = dev_loss
                    torch.save(model.state_dict(), config.save_path) # 把最好的参数存到硬盘
                    improve = "*" # 标记进步了
                    last_improve = total_batch
                else:
                    improve = ""
                
                time_dif = get_time_dif(start_time)
                msg = "Iter: {0:>6}, Train Loss: {1:>5.2}, Train Acc: {2:>6.2%}, Val Loss: {3:>5.2}, Val Acc: {4:>6.2%}, Time: {5} {6}"
                print(msg.format(total_batch, loss.item(), train_acc, dev_loss, dev_acc, time_dif, improve))
                
                model.train() # 【关键】模拟考完，记得切回训练模式继续练
            
            total_batch += 1
            
            # --- 难点 3：早停机制 ---
            # 如果跑了 1000 步都没有进步，说明模型遇到瓶颈了，提前下课
            if total_batch - last_improve > config.require_improvement:
                print("No optimization for a long time, auto-stopping...")
                flag = True
                break
        if flag:
            break

def evaluate(config, model, data_iter, test=False):
    """评估函数：模拟考试"""
    model.eval() # 【关键】切换到评估模式，禁止参数更新，关闭 Dropout
    loss_total = 0
    predict_all = np.array([], dtype=int)
    labels_all = np.array([], dtype=int)
    
    with torch.no_grad(): # 【关键】考试时不许看参考书（不计算梯度，省显存）
        for texts, labels in data_iter:
            outputs = model(texts)
            loss = F.cross_entropy(outputs, labels)
            loss_total += loss
            
            labels = labels.data.cpu().numpy()
            predic = torch.max(outputs.data, 1)[1].cpu().numpy()
            labels_all = np.append(labels_all, labels)
            predict_all = np.append(predict_all, predic)
            
    acc = metrics.accuracy_score(labels_all, predict_all)
    
    # 如果是最终大考 (test=True)，还要打印详细的成绩单（混淆矩阵等）
    if test:
        report = metrics.classification_report(labels_all, predict_all, target_names=config.class_list, digits=4)
        confusion = metrics.confusion_matrix(labels_all, predict_all)
        return acc, loss_total / len(data_iter), report, confusion
    
    return acc, loss_total / len(data_iter)

def test(config, model, test_iter):
    """测试函数：期末大考"""
    # 考试前，先把当初闭关修炼存下来的‘最强参数’加载回来
    model.load_state_dict(torch.load(config.save_path))
    model.eval()
    start_time = time.time()
    
    # 调用评估函数进行最终考试
    test_acc, test_loss, test_report, test_confusion = evaluate(config, model, test_iter, test=True)
    time_dif = get_time_dif(start_time)
    print("Test Loss: {0:>5.2}, Test Acc: {1:>6.2%}".format(test_loss, test_acc))
    print("Time usage:", time_dif)
    print("Precision, Recall and F1-Score...")
    print(test_report)
    print("Confusion Matrix...")
    print(test_confusion)