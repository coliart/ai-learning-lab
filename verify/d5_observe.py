"""D5 观察清单：把训练一步里 8 个中间张量的实际 shape 打印成表。

对应 demo01-basic-classifier/AGNews-TODO.md 的 D5 表格。

取 last_hidden_state 的方式：子类化 AGNewsClassifier，只覆盖 forward 多返回一个值。
不改 src/agnews_model.py —— 生产代码不该为验收让步。

判"一致"的标准（语义判断）：表里写的 64 是 max_length 上限，不是每批的实际长度。
所以 input_ids 的实际 [B, L] 只要 B 对、L <= 64 就算一致，实际 L 写在备注里。
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "demo01-basic-classifier" / "src")
)

from agnews_model import AGNewsClassifier  # noqa: E402
from agnews_train import BATCH_SIZE, MODEL, build_batch, build_optimizer  # noqa: E402
from devices import train_device  # noqa: E402

MAX_LEN = 64


class ObservedClassifier(AGNewsClassifier):
    """forward 额外返回 last_hidden_state，供观察用；行为与原类完全一致。"""

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state  # [B, L, H]
        logits = self.classifier(h[:, 0])  # [B, num_labels]
        return logits, h


def row(
    name: str, expected: str, actual: torch.Tensor | None, ok: bool, note: str = ""
) -> str:
    shape = tuple(actual.shape) if actual is not None else "-"
    mark = "✅" if ok else "❌"
    return f"| `{name}` | `{expected}` | `{shape}` {note} | {mark} |"


def main() -> None:
    device = train_device()
    B = BATCH_SIZE

    torch.manual_seed(0)
    model = ObservedClassifier(MODEL, num_labels=4).to(device)
    model.train()
    optimizer = build_optimizer(model)
    batch = build_batch(device)

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]
    L = input_ids.shape[1]

    optimizer.zero_grad()
    logits, hidden = model(input_ids=input_ids, attention_mask=attention_mask)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()

    H = model.classifier.weight.shape[1]
    w = model.classifier.weight
    g = w.grad

    print(f"device = {device}   B = {B}   L = {L}   H = {H}   max_length = {MAX_LEN}\n")
    print("| 打印项 | 期望 shape | 实际 shape | 是否一致 |")
    print("|---|---|---|---|")
    print(
        row(
            "input_ids",
            "[B, 64]",
            input_ids,
            input_ids.dim() == 2 and input_ids.shape[0] == B and 0 < L <= MAX_LEN,
            f"实际 L={L}",
        )
    )
    print(
        row(
            "attention_mask",
            "[B, 64]",
            attention_mask,
            attention_mask.shape == input_ids.shape,
            f"实际 L={L}",
        )
    )
    print(row("labels", "[B]", labels, labels.shape == torch.Size([B])))
    print(
        row(
            "last_hidden_state",
            "[B, 64, H]",
            hidden,
            hidden.shape == torch.Size([B, L, H]),
            f"实际 L={L}, H={H}",
        )
    )
    print(row("linear.weight", "[4, H]", w, w.shape == torch.Size([4, H])))
    print(row("linear.weight.grad", "[4, H]", g, g is not None and g.shape == w.shape))
    print(row("logits", "[B, 4]", logits, logits.shape == torch.Size([B, 4])))
    print(row("loss", "[]（0 维）", loss, loss.dim() == 0))

    print("\n--- 补充观察 ---")
    print(
        f"loss = {loss.item():.6f}   ln(4) = {torch.log(torch.tensor(4.0)).item():.6f}"
    )
    print(f"hidden.dtype = {hidden.dtype}   hidden.device = {hidden.device}")
    print(f"labels: {tuple(labels.shape)} {labels.dtype} -> 取值 {labels.tolist()}")
    print(
        f"logits 每行元素和 ≠ 1（不是概率，是未过 softmax 的原始分数）: "
        f"min={logits.sum(dim=1).min().item():.4f} max={logits.sum(dim=1).max().item():.4f}"
    )
    print(
        f"softmax 后每行元素和 = {(F.softmax(logits, dim=1).sum(dim=1)).tolist()[:3]} ..."
    )


if __name__ == "__main__":
    main()
