# coding: UTF-8
import torch
from tqdm import tqdm
import time
from datetime import timedelta

# 定义 BERT 需要的特殊字符
PAD, CLS, SEP = '[PAD]', '[CLS]', '[SEP]'

def build_dataset(config):
    """
    第一步：从本地读取 train.txt, dev.txt, test.txt
    并将里面的文字转成数字 ID
    """
    def load_dataset(path, pad_size=32):
        contents = []
        with open(path, 'r', encoding='UTF-8') as f:
            for line in tqdm(f): # tqdm 会显示一个处理进度的百分比
                lin = line.strip()
                if not lin:
                    continue
                # 假设你的数据格式是：新闻标题 + Tab键 + 分类ID
                content, label = lin.split('\t')
                
                # 1. 使用 BERT 的分词器进行分词
                token = config.tokenizer.tokenize(content)
                # 2. 加上 BERT 要求的开头和结尾符号
                token = [CLS] + token + [SEP]
                
                # 3. 将词汇转成对应的 ID
                token_ids = config.tokenizer.convert_tokens_to_ids(token)
                
                seq_len = len(token)
                mask = []
                
                # 4. 填充或截断（统一长度为 32）
                if pad_size:
                    if len(token) < pad_size:
                        # 如果不够长，后面补 0
                        mask = [1] * len(token_ids) + [0] * (pad_size - len(token))
                        token_ids += ([0] * (pad_size - len(token)))
                    else:
                        # 如果太长，直接切断
                        mask = [1] * pad_size
                        token_ids = token_ids[:pad_size]
                        seq_len = pad_size
                
                # 存入列表：(字ID, 标签ID, 实际长度, 遮罩)
                contents.append((token_ids, int(label), seq_len, mask))
        return contents

    # 调用上面的小函数，处理三份数据
    train = load_dataset(config.train_path, config.pad_size)
    dev = load_dataset(config.dev_path, config.pad_size)
    test = load_dataset(config.test_path, config.pad_size)
    return train, dev, test


class DatasetIterater(object):
    """
    第二步：把处理好的列表包装成“迭代器”
    就像超市的传送带，每次送出一批（128个）样本给模型
    """
    def __init__(self, batches, batch_size, device):
        self.batch_size = batch_size
        self.batches = batches
        self.n_batches = len(batches) // batch_size
        self.residue = False  # 记录batch数量是否为整数
        if len(batches) % self.batch_size != 0:
            self.residue = True
        self.index = 0
        self.device = device

    def _to_tensor(self, datas):
        """核心：将普通的 Python 列表变成 PyTorch 的 Tensor，并送到 GPU"""
        # x 对应模型 forward 里的 x[0]
        x = torch.LongTensor([item[0] for item in datas]).to(self.device)
        # y 是真实标签
        y = torch.LongTensor([item[1] for item in datas]).to(self.device)
        # seq_len 是句子的实际长度
        seq_len = torch.LongTensor([item[2] for item in datas]).to(self.device)
        # mask 对应模型 forward 里的 x[2]
        mask = torch.LongTensor([item[3] for item in datas]).to(self.device)
        return (x, seq_len, mask), y

    def __next__(self):
        if self.residue and self.index == self.n_batches:
            batches = self.batches[self.index * self.batch_size: len(self.batches)]
            self.index += 1
            batches = self._to_tensor(batches)
            return batches
        elif self.index >= self.n_batches:
            self.index = 0
            raise StopIteration
        else:
            batches = self.batches[self.index * self.batch_size: (self.index + 1) * self.batch_size]
            self.index += 1
            batches = self._to_tensor(batches)
            return batches

    def __iter__(self):
        return self

    def __len__(self):
        if self.residue:
            return self.n_batches + 1
        else:
            return self.n_batches


def build_iterator(dataset, config):
    """构建迭代器的快捷入口"""
    return DatasetIterater(dataset, config.batch_size, config.device)


def get_time_dif(start_time):
    """计算训练用了多久"""
    end_time = time.time()
    time_dif = end_time - start_time
    return timedelta(seconds=int(round(time_dif)))