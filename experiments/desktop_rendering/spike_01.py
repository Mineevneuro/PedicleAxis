import sys 
import random
from PySide6 import QtCore, QtWidgets, QtGui

class MyWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()

        self.hello = ["hello world"]

        self.button = QtWidgets.QPushButton("Click me!")
        self.reset_button = QtWidgets.QPushButton("Reset")

        self.text = QtWidgets.QLabel("Hello World",
                                     alignment=QtCore.Qt.AlignCenter)

        self.main_layout = QtWidgets.QHBoxLayout(self)
        self.main_layout.addWidget(self.text)
        self.main_layout.addWidget(self.button)
        self.main_layout.addWidget(self.reset_button)

        self.button.clicked.connect(self.magic)
        self.reset_button.clicked.connect(self.reset)

        self.setWindowTitle("PedicleAxis")



    @QtCore.Slot()
    def magic(self):
        self.text.setText(random.choice(self.hello))

    @QtCore.Slot()
    def reset(self):
        self.text.setText("Hello World")



if __name__ == "__main__":
    app = QtWidgets.QApplication([])

    widget = MyWidget()
    widget.resize(1200, 800)
    widget.show()
    

    sys.exit(app.exec())

