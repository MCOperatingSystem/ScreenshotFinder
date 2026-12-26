"""Where the Windows and Mac programs start: ScreenshotFinder.exe (the window) and screenshotfinder-cli.exe."""
import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()        # the helper processes of parallel.py start here too
    if "-cli" in os.path.basename(sys.executable).lower():
        from screenshotfinder.cli import main
    else:
        from screenshotfinder.app import main
    sys.exit(main())
