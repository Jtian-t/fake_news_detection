import pickle
import cn_clip.clip as clip
from cn_clip.clip import load_from_name, available_models
from torch.utils.data import TensorDataset, DataLoader
from transformers import BertTokenizer
import torch
import pandas as pd
from torchvision import datasets, models, transforms
import os
import numpy as np
from PIL import Image

# 数据加载器，针对于幻觉的内容进行补充和修改

def _init_fn(worker_id):
    np.random.seed(42)

def read_pkl(path):
    with open(path,"rb")as f:
        t = pickle.load(f)
    return t
def df_filter(df_data):
    df_data = df_data[df_data['category'] != '无法确定']
    return df_data

def word2input(texts,vocab_file,max_len):
    tokenizer = BertTokenizer(vocab_file=vocab_file)
    token_ids =[]
    for i,text in enumerate(texts):
        token_ids.append(tokenizer.encode(text, max_length=max_len, add_special_tokens=True, padding='max_length',
                             truncation=True))
    token_ids = torch.tensor(token_ids)
    masks = torch.zeros(token_ids.size())
    for i,token in enumerate(token_ids):
        masks[i] = (token != 0)
    return token_ids,masks

class bert_data():
    def __init__(self,max_len, batch_size, vocab_file, category_dict, num_workers=2):
        self.max_len = max_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.vocab_file = vocab_file
        self.category_dict = category_dict

    def load_data(self,path,imagepath,clipimagepath,shuffle,text_only = False):
        # 用于读取文本内容
        self.data = pd.read_excel(path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        clipmodel, _ = load_from_name("ViT-B-16", device=device, download_root='./')
        content = self.data['content'].astype('object').to_numpy()
        # 处理幻觉部分
        humiliation=self.data['humiliation'].astype('object').to_numpy()
        label = torch.tensor(self.data['label'].astype('object').astype(int).to_numpy())

        category = torch.tensor(self.data['category'].astype('object').apply(lambda c: self.category_dict[c]).to_numpy())

        # 这个categories可能是一个长度为二的数组，如果data[领域] 有值的话。 [ [8], [6,4] ]
        categories = []
        for cat1, cat2 in zip(self.data['category'], self.data['领域']):
            if cat2 == "无领域":
                categories.append([self.category_dict[cat1]])
            else:
                categories.append([self.category_dict[cat1], self.category_dict[cat2]])

        token_ids, masks = word2input(content,self.vocab_file,self.max_len)
        ordered_image = pickle.load(open(imagepath,'rb'))
        clip_image = pickle.load(open(clipimagepath, 'rb'))
        clip_text = clip.tokenize(content)
        # clip_text 的 shape [5414,52] clip对于长序列的文本内容，会截断，只处理前52个字符。
        clip_humiliation = clip.tokenize(humiliation)
        datasets =TensorDataset(token_ids,
                                masks,
                                label,
                                category,
                                ordered_image,
                                clip_image,
                                clip_text,
                                clip_humiliation,
        )
        dataloader = DataLoader(
            dataset = datasets,
            batch_size = self.batch_size,
            num_workers = self.num_workers,
            pin_memory = True,
            shuffle = shuffle,
            worker_init_fn = _init_fn
        )
        return dataloader






category_dict =     {
                           "科技": 0,
                            "军事": 1,
                            "教育考试": 2,
                            "灾难事故": 3,
                            "政治": 4,
                            "医药健康": 5,
                            "财经商业": 6,
                            "文体娱乐": 7,
                            "社会生活": 8
                        }

# loader=bert_data(197,12,"../pretrained_model/chinese_roberta_wwm_base_ext_pytorch/vocab.txt",category_dict,0)
# train_loader = loader.load_data("../weibo21_humiliation/train_2_domain.xlsx",'../data_weibo21/train_loader.pkl','../data_weibo21/train_clip_loader.pkl',True)
# # test_loader=loader.load_data("../weibo_humiliation/test_2_domain.csv",'../data/test_loader.pkl','../data/test_clip_loader.pkl',shuffle=False)
# print(train_loader)
# print("nihao")