"""Start the server-local interactive YOLO application."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.app.tui import TrainingApp
if __name__ == '__main__':
    TrainingApp().run()
