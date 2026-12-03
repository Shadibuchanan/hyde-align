"""Run the same paired reader protocol on MiniLM evidence."""
from pathlib import Path
import sys

from reader import main


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), "dense")
