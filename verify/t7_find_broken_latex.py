"""T7: 找出 Markdown 里丢失反斜杠的 LaTeX（导出 ChatGPT 对话时的常见损坏）。

为什么要一个独立脚本，而不是用全文搜索 `rac`：
    "\frac{..}" 丢失反斜杠后首字符会变成 r，任何用来描述这条规则的文档
    都会命中自己。所以检测器把模式拼接成运行时构造，并排除本文件与审计/计划类文档。

用法:
    uv run python verify/t7_find_broken_latex.py <根目录> [--include-own]

退出码: 0 = 未发现损坏；1 = 发现损坏（同时列出文件与行号）。
"""

import re
import sys
from pathlib import Path

import _utf8  # noqa: F401

# 损坏的 LaTeX 有两种形态，必须分开判定：
#   (a) 反斜杠被吞，命令首字母也随之丢失：\frac -> rac，\theta -> heta，\rho -> rho
#   (b) \times -> times：命令整体保留，只是丢了反斜杠
# 拼接构造，避免本文件自身出现可被匹配的连续模式
# 每条 = (残片, 残片后面必须紧跟的 LaTeX 特征)
# 要求后续特征，才能把 "rac{" 与合法标识符 "lambda"、"theta" 区分开
_COMMANDS_MISSING_SLASH = [
    ("r" + "ac{", None),      # \frac{ -> rac{
    ("h" + "eta", "_"),       # \theta_ -> heta_
    ("r" + "ho", "_"),        # \rho_   -> rho_
    ("l" + "ambda", "_"),     # \lambda_ -> ambda_
]
_TIMES_MISSING_SLASH = "t" + "imes"

# 文档/审计类文件里会**故意**提到这些残片，默认跳过
_SKIP_NAMES = {
    "t7_find_broken_latex.py",
    "2026-12-10-verify-run-log.md",
    "AI-Study-Library-Audit-2026-12-10.md",
    "AI-Study-Audit-v1.1-Recheck-2026-12-10.md",
    "AI-Study-Next-Plan.md",
}


def scan_line(line: str) -> list[str]:
    """返回该行命中的残片列表；base64 行直接跳过。"""
    if "base64" in line:
        return []
    found = []
    # (a) 残片本身前面既不是反斜杠也不是字母（\frac 的 "frac" 前面是反斜杠，故不命中）
    for cmd, must_follow in _COMMANDS_MISSING_SLASH:
        pattern = r"(?<![\\A-Za-z])" + re.escape(cmd)
        if must_follow is not None:
            pattern += re.escape(must_follow)
        if re.search(pattern, line):
            found.append(cmd)
    # (b) \times -> times：无法与英文单词 times / 参数名 times 区分，
    #     因此只在**明显像公式行**时（含 $ 或 \ 或 = 号两侧是数字/变量）作低置信提示
    looks_like_math = ("$" in line) or ("\\" in line)
    pattern = r"(?<![\\A-Za-z])" + re.escape(_TIMES_MISSING_SLASH) + r"(?![A-Za-z])"
    if looks_like_math and re.search(pattern, line):
        found.append(_TIMES_MISSING_SLASH + "(低置信)")
    return found


def scan(path: Path, include_own: bool) -> list[tuple[int, str, str]]:
    if not include_own and path.name in _SKIP_NAMES:
        return []
    hits: list[tuple[int, str, str]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return hits
    for lineno, line in enumerate(text.splitlines(), start=1):
        found = scan_line(line)
        if found:
            hits.append((lineno, found[0], line.strip()[:120]))
    return hits


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    include_own = "--include-own" in sys.argv
    root = Path(args[0]) if args else Path("..")
    if not root.exists():
        print(f"路径不存在: {root}")
        return 2

    # ---- 自检：检测器不能把正确写法判成损坏，也不能漏掉损坏写法 ----
    # 样本用拼接构造，避免本文件自身出现可被匹配的连续模式
    good_times = "\\" + "times"
    good_frac = "\\" + "f" + "rac{1}{2}"
    self_checks = [
        (f"x {good_times} y", True, "正确的 times 不应命中"),
        (f"seq {good_times} seq", True, "正确的 times 不应命中（两侧有空格）"),
        (f"$x$ {'t'}{'imes'} $y$", False, "公式上下文中丢失反斜杠的 times 必须命中"),
        (f"a {'r'}{'ac'}{{1}}{{2}}", False, "丢失反斜杠的 frac 必须命中"),
        (good_frac, True, "正确的 frac 不应命中"),
        ("time and timeout", True, "自然英文 time 不应命中"),
        ("trace{", True, "自然英文 trace 不应命中"),
        ("lambda x: x", True, "Python 的 lambda 不应命中"),
        ("def retry(times):", True, "Python 参数名 times 不应命中（非公式行）"),
        ("x_" + "heta_i", False, "损坏的 theta 下标必须命中"),
    ]
    for sample, should_be_clean, desc in self_checks:
        hit = bool(scan_line(sample))
        ok = hit != should_be_clean
        flag = "OK " if ok else "FAIL"
        print(f"[自检 {flag}] {desc}: {sample!r} -> 命中={hit}")
        if not ok:
            print("检测器本身有缺陷，终止。")
            return 3

    total = 0
    files = sorted(p for p in root.rglob("*.md") if ".venv" not in p.parts)
    for path in files:
        hits = scan(path, include_own)
        if hits:
            total += len(hits)
            print(f"\n{path.relative_to(root)}  命中 {len(hits)} 行")
            for lineno, frag, snippet in hits[:5]:
                print(f"  L{lineno}  [{frag}]  {snippet}")
            if len(hits) > 5:
                print(f"  ... 其余 {len(hits) - 5} 行省略")

    print(f"\n扫描 {len(files)} 个 md 文件，命中 {total} 行")
    if total:
        print("提示：这是导出时丢失反斜杠，不是内容错误；修复时只补反斜杠，不要改公式本身。")
        return 1
    print("未发现损坏的 LaTeX 残片。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
