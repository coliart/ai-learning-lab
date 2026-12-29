# Demo01 正规版 · D2-D5 待填代码

> 这里是骨架。**不要直接复制给助手让它一次写完**，按 D2→D5 一天一段，
> 每段先自己写，跑出结果，再对照 Week-1 计划里的完成标准。

## D2 `src/agnews_dataset.py`

```python
from torch.utils.data import Dataset


class AGNewsDataset(Dataset):
    """hf: fancyzhx/ag_news，字段 text / label(0..3)。

    需要回答：
    - __getitem__ 返回什么？(input_ids, attention_mask, label) 各自 shape、dtype？
    - 为什么 tokenizer 用 truncation=True, max_length=64？
    - collate 交给 DataLoader 默认实现时，为什么 batch 后是 [B, 64] 而不是 [64, B]？
    """

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = 64):
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int):
        raise NotImplementedError
```

## D3 `src/agnews_model.py`

```python
from torch import nn


class AGNewsClassifier(nn.Module):
    """BertModel + Linear(768, 4)。不用 AutoModelForSequenceClassification。"""

    def __init__(self, encoder_name: str = "distilbert-base-uncased", num_labels: int = 4):
        raise NotImplementedError

    def forward(self, input_ids, attention_mask):
        # 目标：logits shape = [B, 4]
        # 提示：last_hidden_state 是 [B, L, H]；[:, 0] 取 [B, H]
        raise NotImplementedError
```

## D4 `src/agnews_train.py`

```python
"""手写训练循环：forward -> loss -> backward -> step。

D3 的"故意失败"：把 label 传成 one-hot（shape [B, 4]），观察并记录报错原文，
然后改为 1 维 [B] 的 int64，再跑通。
"""
```

## D5 观察清单

| 打印项 | 期望 shape | 实际 | 是否一致 |
|---|---|---|---|
| `input_ids` | `[B, 64]` | | |
| `attention_mask` | `[B, 64]` | | |
| `labels` | `[B]` | | |
| `last_hidden_state` | `[B, 64, H]` | | |
| `linear.weight` | `[4, H]` | | |
| `linear.weight.grad` | `[4, H]` | | |
| `logits` | `[B, 4]` | | |
| `loss` | `[]`（0 维） | | |

> 注：表里的 `64` 是 `max_length` 上限，不是每个 batch 的实际长度。
> `L` 是当前 batch 内最长样本的 token 数（`<= 64`），实测全量 15000 个 batch 的 `L` 取值有 33 种（32~64），不恒为 64。

## D6 `src/agnews_train.py`（扩展）+ `verify/d6_train_loop.py`

D5 只验证了"一个 batch 能走完四步"。D6 做**多 epoch 训练 + 准确率评估**，
目标是看到 loss 真的下降、准确率真的上升 —— 这才叫"训练成功"，不是"没报错"。

```python
"""多 epoch 训练循环。

需要回答：
- 为什么必须先 model.train() 再训练、先 model.eval() 再评估？
- 评估时为什么要 torch.no_grad()？不加会怎样？
- 准确率为什么要在没参与训练的数据上算？在训练集上算会得到什么数？
"""


def evaluate(model, dataloader, device) -> tuple[float, float]:
    """返回 (平均 loss, 准确率)。"""
    raise NotImplementedError


def train_epochs(model, optimizer, train_loader, val_loader, device, epochs: int):
    raise NotImplementedError
```

切分：已 `shuffle(seed=20)`，按顺序取前 160 条作训练、后 40 条作验证。
`AGNewsDataset` 不需要改 —— 切分在外面做，实例化时传不同切片即可。
