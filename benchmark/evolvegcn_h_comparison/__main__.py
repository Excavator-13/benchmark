"""允许 ``python -m benchmark.evolvegcn_h_comparison`` 直接调用阶段化 CLI。"""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
