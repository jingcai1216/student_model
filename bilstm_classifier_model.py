import torch
import torch.nn as nn
from config import Config

conf = Config()


class BiLSTMModel(nn.Module):
    def __init__(self):
        super(BiLSTMModel, self).__init__()
        # 定义embedding
        self.embedding = nn.Embedding(conf.bert_config.vocab_size, conf.embed_size)

        # 定义lstm
        self.lstm = nn.LSTM(input_size=conf.embed_size,
                            hidden_size=conf.hidden_size_lstm,
                            num_layers=conf.num_layers,
                            bidirectional=True,
                            batch_first=True)
        # 定义dropout
        self.dropout = nn.Dropout(conf.dropout)
        # 定义全连接层
        self.fc = nn.Linear(conf.hidden_size_lstm * 2, conf.num_classes)
    def forward(self, input_ids, attention_mask):
        # 1、获取embedding
        # [batch_size, seq_len, embed_size]
        embed = self.embedding(input_ids)
        # 2、创建掩码，过滤 [CLS] (101) 和 [SEP] (102)
        cls_token_id = 101
        sep_token_id = 102
        cls_sep_mask = (input_ids != cls_token_id) & (input_ids != sep_token_id)
        # 有效的mask
        # [batch_size, seq_len]
        valid_mask = attention_mask & cls_sep_mask
        # [batch_size, seq_len, 1]
        valid_mask_embed = valid_mask.unsqueeze(-1)
        # 3、有效的embed， 广播机制
        # [batch_size, seq_len, embed_size]
        embed = embed * valid_mask_embed
        # 4、LSTM 层
        # [batch_size, seq_len, hidden_size*2]
        lstm_out, _ = self.lstm(embed)

        # 5、valid lstm_out， 广播机制
        # [batch_size, seq_len, hidden_size*2]
        valid_lstm_out = lstm_out * valid_mask_embed
        # 6、平均池化
        # 求和， [batch_size, hidden_size*2]
        sum_hidden = valid_lstm_out.sum(dim=1)
        print(sum_hidden)
        # 计算数量, [batch_size, 1]
        valid_token_count = valid_mask_embed.sum(dim=1) + 1e-10
        # 平均， [batch_size, hidden_size*2]， 广播机制
        hidden = sum_hidden / valid_token_count

        # 7、Dropout 和全连接层
        hidden = self.dropout(hidden)
        # [batch_size, num_classes]
        logits = self.fc(hidden)

        return logits


# 进行模型测试
if __name__ == '__main__':
    # 编写测试数据
    input_ids = torch.LongTensor([[101, 23, 34, 48, 66, 102, 0, 0], [101, 23, 88, 102, 0, 0, 0, 0]])
    attention_mask = torch.LongTensor([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]])
    model = BiLSTMModel()
    logits = model(input_ids, attention_mask)
    print(logits)
