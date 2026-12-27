"""D3：AG News 分类器 = 编码器 + 线性分类头。

刻意不用 AutoModelForSequenceClassification：
手写 h[:, 0] -> Linear 这一段，才看得清 [CLS] 是怎么变成 4 维 logits 的。

shape 流：
    input_ids [B, L]  attention_mask [B, L]
        -> encoder
    last_hidden_state [B, L, H]
        -> [:, 0]  （取每句第 0 个位置 = [CLS]）
    cls [B, H]
        -> Linear(H, num_labels)
    logits [B, num_labels]
"""

from torch import nn
from transformers import AutoModel


class AGNewsClassifier(nn.Module):
    """BertModel + Linear(768, 4)。不用 AutoModelForSequenceClassification。"""

    def __init__(
        self,
        encoder_name: str = "distilbert-base-uncased",
        num_labels: int = 4,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        # 从 config 读，而不是写死 768：换 bert-large（hidden=1024）时自动适配。
        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        # 必须传 attention_mask：否则 [PAD] 的 0 会被当成真实 token 参与注意力，
        # 污染 [CLS] 的表示，且同一句话在不同 batch 里结果不一致。
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]  # [B, H]
        logits = self.classifier(cls)  # [B, num_labels]
        return logits
