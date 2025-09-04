from bert_classifer_model import BertClassifier
from config import Config
import numpy as np
import torch
from utils import build_dataloader
from train import model2dev
# 初始化配置
conf = Config()

train_dataloader, test_dataloader, dev_dataloader=build_dataloader()
model = BertClassifier()
model.load_state_dict(torch.load(conf.model_save_path))
model.to(conf.device)
# 4、打印量化前的模型
print('量化前的模型')
print(model)
model.eval()

# 5、量化前模型验证，打印准确率和f1值
report, accuracy, precision, recall, f1score=model2dev(model,dev_dataloader,conf.device)
print(accuracy)
print(f1score)
# 6、模型动态量化，量化为int8
quantized_model=torch.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8)
# 7、打印量化后的模型
print('量化后的模型')
print(quantized_model)
# 8、模型推理并评估，并打印f1值和准确率
report, accuracy, precision, recall, f1score=model2dev(quantized_model,dev_dataloader,conf.device)
print(accuracy)
print(f1score)
# 9、模型保存，注意保存整个模型，不只是保存模型权重
torch.save(quantized_model, conf.bert_model_quantization_model_path)
print("模型保存完毕！")



















