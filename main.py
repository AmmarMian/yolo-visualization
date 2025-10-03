"""
Educational YOLO Object Detection Application

Entry point for the PyQt6 application demonstrating YOLO object detection
with real-time feature visualization for educational purposes.
"""

import sys
from PyQt6.QtWidgets import QApplication
from main_window import MainWindow


def main():
    """Initialize and run the application."""
    # Create Qt Application
    app = QApplication(sys.argv)
    app.setApplicationName("Educational YOLO Detection")
    app.setOrganizationName("Educational Tools")

    # Create and show main window
    window = MainWindow()
    window.show()

    # Run application event loop
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
