from PySide6 import QtCore, QtWidgets


class Calculator(QtCore.QObject):
    result = QtCore.Signal(object)
    
    def calculate(self, a, b):
        result = a + b
        self.result.emit(result)


class Receiver(QtCore.QObject):
    @QtCore.Slot(object)
    
    def receive(self, result):
        print(result)

calculator = Calculator()
receiver = Receiver()

calculator.result.connect(receiver.receive)

calculator.calculate(10, 20)