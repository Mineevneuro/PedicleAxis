class Study:
    ALLOWED_MODALITIES = ("CT", "MR")

    def __init__(self, patient_name, modality):
        self.patient_name = patient_name

        modality = modality.upper()
        if modality not in self.ALLOWED_MODALITIES:
            raise ValueError(f"modality must be one of {self.ALLOWED_MODALITIES}, got {modality!r}")
        self.modality = modality                                         
        self.series = []

    def add_series(self, new_series):
        self.series.append(new_series)

    def summary(self):
        return f"ФИО {self.patient_name}, модальность {self.modality}, {len(self.series)} серии"

class SpineStudy(Study):
    def __init__(self, patient_name, modality, level):
        super().__init__(patient_name, modality)
        self.level = level

    def summary(self):
        return super().summary() + f", уровень {self.level}"

class Series:
    def __init__(self, description, slice_count, slice_thickness):
        self.description = description
        self.slice_count = slice_count
        self.slice_thickness = slice_thickness


ax  = Series("Axial T2", 40, 3.0)
sag = Series("Sag" \
"ittal T1", 15, 4.0)

s = SpineStudy("Иванов", "mr", "L4-L5")
s.add_series(ax)
s.add_series(sag)

print(s.summary())
print(s.series[0].description)
print(s.series[1].slice_count)

ax.slice_count = 100

print(s.series[0].slice_count)
print(s.series[0] is ax)














class Calculator(QtCore.QObject):
    result = QtCore.Signal(object)
    
    def calculate(self, a, b):
        result = a + b
        self.result.emit(result)


class Receiver(QtCore.QObject):
    @QtCore.Slot(object)
    
    def receive(self, result):
        print(result)

calculator = Calculator(10, 20)
receiver = Receiver()

calculator.result.connect(receiver.receive)

calculator.calculate