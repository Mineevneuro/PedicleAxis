1. Technology stack
Языки, библиотеки, фреймворки
- Main language - python 3.12.13
- Backend - FastAPI
- DICOM reading - simpleITK
- NifTI reading - simpleITK
- Работа с массивами - NumPy 2.5.5
- Image Processing - scikit-image/sciPy
- численная оптимизация - SciPy
- CT visualisation - NiiVue, vtk.js
- Testing - pytest
- Хранение состояний - RAM, file manager
- Version control - git

2. System architecture
Компоненты системы и их взаимодействие
- Interface - pyside6 6.9.3
- Rendering - VTK 9.7.2
- DICOM - SimpleITK 2.5.8
- вычислительный core - python или C++
- target OS - cross platform (MacOS ARM64)


3. Data processing pipeline
Последовательность обработки КТ


4. Data Representation
Внутреннее представление томов, масок, координат и траекторий

5. Module responsibilities
Ответственность каждого программного модуля

6. User workflow
Последовательность действий пользователя

7. Testing strategy
Как проверяем работоспособность компонентов

8. Implementation roadmap
Порядок разработки