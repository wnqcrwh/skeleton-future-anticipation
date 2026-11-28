import sys

from skeleton_future_anticipation.training import main

if __name__ == "__main__":
    main(["--evaluate-only", *sys.argv[1:]])
