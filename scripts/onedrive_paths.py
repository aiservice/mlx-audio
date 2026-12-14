import sys
from pathlib import Path


class OneDrivePaths:
    @staticmethod
    def get_root() -> Path:
        if sys.platform.startswith("win"):
            return Path(r"D:\OneDrive")
        if sys.platform.startswith("linux"):
            return Path("/www/OneDrive")
        return Path("/Users/aiisen/Downloads/OneDrive")