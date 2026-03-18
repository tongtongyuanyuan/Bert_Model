# coding: UTF-8
import torch
import torch.nn as nn
import os
from transformers import BertModel, BertTokenizer, BertConfig

class Config(object):
    def __init__(self, dataset):
        self.model_name = "bert"
        self.data_path = "/workspace/toutiao/data/data/"
        self.train_path = self.data_path + "train.txt"  # 训练集
        self.dev_path = self.data_path + "dev.txt"  # 验证集
        self.test_path = self.data_path + "test.txt"  # 测试集
        self.class_list = [
            x.strip() for x in open(self.data_path + "class.txt").readlines()
        ]  # 类别名单
        
        self.save_path = '/workspace/toutiao/src/saved_dict'
        if not os.path.exists(self.save_path):
            os.mkdir(self.save_path)
        self.save_path += "/" + self.model_name + ".pt"  # 模型训练结果
        
        self.bert_path = "/workspace/toutiao/data/bert_pretrain"
        self.bert_config = BertConfig.from_pretrained(self.bert_path)
        
        # --- 补充 tokenizer，处理文本必备 ---
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        
        self.hidden_size = 768
        self.num_classes = len(self.class_list)

        # --- 刚才漏掉的参数，必须在 __init__ 里面，和上面对齐 ---
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = 128
        self.pad_size = 32
        self.learning_rate = 5e-5
        self.num_epochs = 3
        self.require_improvement = 1000

class Model(nn.Module):
    def __init__(self, config):
        super(Model, self).__init__()
        self.bert = BertModel.from_pretrained(config.bert_path,
                                              config=config.bert_config)
        self.fc = nn.Linear(config.hidden_size, config.num_classes)

    def forward(self, x):
        # 输入的句子
        context = x[0]
        mask = x[2]
        # 对padding部分进行mask, 和句子一个size, padding部分用0表示, 比如[1, 1, 1, 1, 0, 0]
        out = self.bert(context, attention_mask=mask)
        out = self.fc(out.pooler_output)
        return out