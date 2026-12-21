"""D2：AG News 数据集（A 路线：__getitem__ 时逐条 tokenize，不在此处 padding）。

设计结论（来自 t6 + D2 签名约束）：
- 每个样本的 label 必须是 0 维 tensor：DataLoader 的默认 collate 用 torch.stack，
  stack 会在最前面加一维，0 维 x B 个 -> [B]，正好是 CrossEntropyLoss 要的 int64 [B]。
  若返回 [1]，stack 后是 [B, 1]（2 维），CrossEntropyLoss 会报
  "0D or 1D target tensor expected"。
- __getitem__ 不 padding：各样本长度不同，[B, L] 的 L 交由 DataCollatorWithPadding
  在 collate 阶段按当前 batch 的最长样本动态决定，避免短句被补到 max_length 造成浪费。
- truncation=True + max_length=64：AG News 有长文本，超过模型位置编码上限会出错，
  且固定上限才能控制显存/算力。
"""

import torch
from torch.utils.data import Dataset


class AGNewsDataset(Dataset):
    """hf: fancyzhx/ag_news，字段 text / label(0..3)。

    需要回答：
    - __getitem__ 返回什么？(input_ids, attention_mask, label) 各自 shape、dtype？
    - 为什么 tokenizer 用 truncation=True, max_length=64？
    - collate 交给 DataLoader 默认实现时，为什么 batch 后是 [B, 64] 而不是 [64, B]？
    """

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer,
        max_length: int = 64,
    ) -> None:
        # 构造期快速失败：两者不等长时 __len__ 与实际可取下标不一致，
        # 错误会推迟到训练中途才暴露。
        assert len(texts) == len(labels), (
            f"texts({len(texts)}) 与 labels({len(labels)}) 长度不一致"
        )
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        # 逐条编码：不传 padding，长度保持本条的真实 token 数（不超过 max_length）。
        enc = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length,
        )
        return {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),  # [L]
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),  # []
        }
