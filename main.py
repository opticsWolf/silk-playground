# main.py
import sys

from PySide6.QtWidgets import QApplication

from config import APP_NAME, APP_ORG
from main_window import MainWindow



def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_ORG)
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
