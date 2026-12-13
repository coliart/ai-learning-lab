"""Windows 控制台统一 UTF-8 输出（本机代码页为 936/GBK）。在本仓库脚本里 `import _utf8` 即可。"""

import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
