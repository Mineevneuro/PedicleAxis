# PedicleAxis — Engineering & Architecture Consolidation

**6 декабря 2026 · v0.1 · Research prototype**

Для релиза CS50x v0.1 действует [утверждённый Scope Freeze](releases/v0.1-scope.md), Agent Hub #286. Приведённый ниже общий план и Definition of Done сохраняются как архитектурный контекст. Актуальные критерии сдачи и критический путь релиза приведены в §8 Scope Freeze.

## 1. Цель и границы MVP

Полуавтоматическое планирование транспедикулярных траекторий L1–L5 по CT и готовой segmentation mask. Цель: максимизировать консервативную оценку угловой устойчивости при фиксированных радиусе и длине винта. Desktop: PySide6, VTK, MPR. MVP — 24 декабря; CS50 — 31 декабря. Не клинический продукт; автоматическая сегментация, биомеханика, трансляционная погрешность и клиническая валидация вне MVP.

## 2. Состояние исследований

Исторические результаты, сообщённые в диалоге; текущий репозиторий не инспектировался.

| Параметр | Результат |
|---|---|
| Dataset | VerSe19 validation, sub-verse010 |
| L4 label | 23 |
| ROI ZYX | 56 × 103 × 91 |
| Foreground | 57 440 voxels |
| Spacing | 1 × 1 × 1 mm |
| Max EDT | 13.0384 mm |
| Skeleton / graph | 349 nodes, 461 edges |
| Mesh | 5454 vertices, 10932 triangles |
| Последний 2D эксперимент | 17 280 → 1 358 направлений (−92.1%) |

Последний результат относится к одному локальному сечению L4 (Z = −2 mm), не к валидированному 3D planner. Автоматическое определение P и E пока гипотеза.

## 3. ADR: hybrid voxel + mesh

**Решение для MVP, 7 декабря 2026:** voxel mask — каноническая геометрия. Mesh — производное представление в LPS, mm, обязательное для визуализации и опциональное для evaluator. Математическое ядро работает через геометрический контракт. Существующий voxel pipeline сохраняется.

![Архитектура](figures/architecture.png)

| Voxel | Mesh |
|---|---|
| ROI, EDT, connected components | Ray–triangle intersections |
| Body core, PCA, canal detection | Closest point on triangle |
| HU sampling через CT | Surface normals, plane cuts |
| Candidate prefilter | Collision/containment verification |
| Canonical labelmap | 3D visualization |

Mesh не восстанавливает утраченную анатомическую информацию. Субвоксельные координаты — вычислительная точность, не доказательство анатомической точности. STL хранит координаты вершин, но не гарантирует сохранение единиц, системы координат и метаданных КТ. Обратная вокселизация не нужна: обе модели существуют одновременно.

Расчётная поверхность: unsmoothed, без decimation. Отдельная визуальная поверхность допустима. Проверять closed/watertight, topology, normals, координаты и ROI padding. Не принимать unsigned distance за признак нахождения внутри.

## 4. Координаты

NumPy ZYX; физическое пространство XYZ, LPS, mm. Origin — центр вокселя (0,0,0). Spacing XYZ, direction R. Для индекса i в XYZ:

$$p=o+R(i\odot h),\qquad i=R^{-1}(p-o)\oslash h.$$

`Volume.zyx_to_physical()` и `physical_to_zyx()` должны обрабатывать перестановку осей. Crop меняет origin. EDT sampling = spacing[::-1] для ортогональной сетки. При mesh extraction не применять spacing дважды; учитывать direction и origin. Проверять CT/mask geometry, affine round trip, rotated/anisotropic synthetic data. Никакого обязательного isotropic resampling.

## 5. Anatomical Analysis

Функциональные области E (entry), P (pedicle corridor), B (body target). Полная семантическая сегментация не обязательна.

- Body core: EDT ≥ 7 mm — экспериментальный порог, не универсальная анатомическая константа.
- PCA/SVD в физическом пространстве; предварительно визуально приемлемо для L1–L5 одного пациента. Ориентация знаков осей, перестановка при близких eigenvalues, патологическая анатомия — ограничения.
- Skeletonization Lee + 26-connected graph: наблюдался цикл, соответствующий каналу; ветвление не обеспечивает устойчивое выделение ножек. Не блокировать MVP.
- Canal: локальные axial sections, `binary_fill_holes(section) & ~section`, ограниченный background EDT. Не путать любую замкнутую полость с каналом.
- P: латеральные костные интервалы относительно canal; sagittal connected components и morphological opening — гипотезы, не подтверждённая сегментация.
- E: луч из B через P, пересечение posterior surface; проверка анатомической области, непрерывности внутрикостного пути, multiple intersections. Не считать первый выход автоматически правильной точкой входа.

## 6. Planner / Evaluator

Pipeline: body targets → pedicle gates → directions → posterior intersection → entry filter → fixed r/L trajectory → nominal geometric checks → angular score → ranking → MPR/3D. Пользователь задаёт r/L для одного поиска. Objective — conservative angular robustness bound, minimum clearance — дополнительная метрика. Ручные E/P/B допустимы как fallback. Формализация Midline/Wiltse — post-MVP.

Evaluator не зависит от автоматического поиска landmarks. Input: E, unit u, r, L, fixed evaluation interval, geometry backend. Output: nominal cylinder status (если проверен), capsule certificate status, clearance profile, angular bound, limiting depth, entry-zone status, failure reason. Не смешивать отсутствие достаточного сертификата с доказанным пробоем цилиндра.

$$p(s)=E+s u,\quad \Delta=\inf_{s\in[s_0,L]}2\arcsin\left(\min\left(1,\frac{D(p(s))-r}{2s}\right)\right).$$

Формула применима при s0>0 и неотрицательном запасе на всём интервале. См. mathematical_foundations.md для корректировок дискретизации. Entry zone отдельно; не выдавать сертификат всего винта при исключённом участке.

Предлагаемый интерфейс: `geometry.clearance_lower_bound(point)` — возвращает именно нижнюю оценку расстояния до дополнения выбранной области; `geometry.contains(point)` и `geometry.ray_intersections(...)` отдельно. Unsigned `distance_to_boundary` недостаточен для сертификата.

## 7. Mesh engine

VTK: `vtkDiscreteFlyingEdges3D` / `vtkFlyingEdges3D`, `vtkPolyData`, `vtkStaticCellLocator`, `vtkOBBTree`, `vtkCutter`, `vtkImplicitPolyDataDistance`, `vtkCollisionDetectionFilter`. Проверить фактические API и conventions установленной версии. Collision alone не доказывает containment; sign зависит от корректности поверхности. Пространственный locator строится один раз на ROI, а не на каждую точку.

## 8. Decision gate: ограниченный эксперимент

Одинаковые физические траектории и r/L/interval. Сравнить A raw voxel-center EDT, B conservative EDT, C exact voxel-union boundary (exposed faces), D unsmoothed Marching Cubes mesh. Сначала analytic sphere/cylinder, затем L4. Отдельно проверить entry intersections.

Метрики: profile errors, min clearance, bound, limiting depth, rank agreement, время построения и запросов, память. Raw EDT — baseline, не сертификат. Mesh — сертификат только относительно корректно определённой mesh geometry; перенос на voxel union требует отдельного обоснования.

Timebox: 1–2 рабочих дня после evaluator. Если mesh не проходит проверки либо задерживает интеграцию, corrected EDT остаётся backend; mesh — визуализация и проверенные ray intersections. Если нижняя оценка EDT слишком консервативна, exact voxel boundary — альтернативный backend. Не ослаблять критерии скрытно ради демонстрации.

## 9. План

| Даты | Deliverable |
|---|---|
| 7–9 Dec | Independent evaluator, analytic synthetic tests |
| 10–12 Dec | Optional timeboxed mesh comparison if it fits the critical path |
| 13–16 Dec | Candidate planner; manual landmarks fallback |
| 17–20 Dec | PySide6/VTK/MPR integration |
| 21–24 Dec | End-to-end MVP, additional cases, error handling |
| 25–31 Dec | README, demo video, CS50 submission |

Это предложенный график, не гарантия. При отставании сокращать автоматизацию, не корректность координат и evaluator. Не менять структуру репозитория ради эстетики.

Definition of Done: загрузить CT + mask, выбрать уровень и сторону, задать r/L и подтвердить E/P/B при необходимости. Получить траекторию либо прозрачный отказ. Показать результат в MPR и на производном 3D mesh, вывести clearance, intraosseous bound, интервал оценки и отдельный entry-zone status. Research-only disclaimer.

## 10. После MVP

Сравнение min clearance, mean clearance и angular criterion на одинаковых кандидатах. Независимая проверка вращения цилиндров, patient-level held-out data, статистика. Сохранять версии данных, параметры, код, результаты. Публичный README: принцип, demo, setup, limitations; подробная математика отдельно. Zenodo/ORCID — опционально после релиза. Научный приоритет не установлен.

**Критический путь:** #266 evaluator → #267 planner → #268 desktop integration → #269 MVP verification → #270 CS50. Первый шаг #266 — угловая оценка на аналитическом clearance backend.
