"""Start the Discord bot: ``python -m bot``."""

import logging
import os
import sys

from bot.client import build_client
from bot.config import BotConfig


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        config = BotConfig.from_env(os.environ)
    except ValueError as exc:
        print(f"vod2shorts bot: {exc}", file=sys.stderr)
        sys.exit(2)
    build_client(config).run(config.token, log_handler=None)


if __name__ == "__main__":
    main()
