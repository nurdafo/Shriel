# Лицензии компонентов

Проверено по файлам LICENSE в `third_party/` и по документам, приложенным к весам (декабрь 2026).
Это не юридическая консультация: перед продажей результатов или сервиса покажите таблицу юристу.

| Компонент | Где в проекте | Код | Веса / данные | Коммерческое использование |
|---|---|---|---|---|
| MHR (Momentum Human Rig, Meta) | `third_party/MHR`, `models/mhr/assets` | Apache-2.0 | Apache-2.0 | да |
| SAM 3D Body (Meta) | `third_party/sam-3d-body`; веса DINOv3 (основные) `models/sam3dbody/dinov3/`, ViT-H (сравнение) `models/SAM 3D body/model.ckpt` | SAM License (19.11.2025) | SAM License, доступ на HF по запросу; SHA-256 совпадают с HF | да; запрещены военные цели, ITAR, ядерная отрасль, шпионаж, оружие; соблюдать санкции и экспортный контроль; при распространении прикладывать текст лицензии |
| DINOv3 (Meta), код бэкбона SAM 3D Body | `third_party/dinov3` (загружается локально, без torch.hub) | DINOv3 License (19.08.2025) | веса бэкбона входят в `model.ckpt` SAM 3D Body | да; те же ограничения, что у SAM License (санкции, ITAR, военное, ядерное, шпионаж, оружие); при распространении прикладывать текст лицензии; упоминать DINOv3 в публикациях |
| SAM 2.1 (Meta) | `third_party/sam2`, `models/sam2` | Apache-2.0 | Apache-2.0 | да |
| COLMAP / pycolmap 4.2 | pip `pycolmap` | BSD | — | да (используется CPU SIFT; SiftGPU не используется) |
| VGGT (Meta) | `third_party/vggt` | VGGT License + Acceptable Use Policy | VGGT-1B: CC-BY-NC (только сравнение); VGGT-1B-Commercial: VGGT License | только веса Commercial (`models/SAM 3D body/vggt_1B_commercial.pt`, SHA-256 совпадает с HF; LICENSE — `models/vggt/VGGT-1B-Commercial/`), с ограничениями AUP |
| MediaPipe (pose heavy, face, selfie_multiclass, hair) | pip `mediapipe`, `models/*.task`, `*.tflite` | Apache-2.0 | Apache-2.0 | да |
| PyTorch3D | собран из исходников в `.venv` | BSD-3-Clause | — | да |
| BiRefNet | `models/birefnet.onnx` | MIT | MIT | да |
| FLAME 2023 Open (MPI-IS) | `models/flame/flame2023_Open.pkl` | — | CC-BY-4.0 (по Readme из архива) | да, с указанием авторства (Li et al., SIGGRAPH Asia 2017) |
| FLAME masks, встраивание MediaPipe→FLAME | `models/flame/FLAME_masks.pkl`, `models/flame/mp_embedding/` | — | условия сайта FLAME | проверить на flame.is.tue.mpg.de перед продажей |
| Blender 5.3 (внешний процесс) | `tools/blender/*.py` | GPL | — | да; результаты (GLB) не попадают под GPL; скрипты bpy при распространении — GPL |
| LPIPS / DINOv2 (только метрики) | pip | BSD / Apache-2.0 | — | да |
| SMPL-X (эталон B0/H0 для сравнения «было/стало») | `models/SMPLX_NEUTRAL_2020.npz` | — | MPI, только некоммерческое | нет (коммерческая лицензия — Meshcapade); в основном конвейере не используется |
| MICA, DECA | не установлены | MPI NC | NC (+ InsightFace NC, BFM) | нет |
| VHAP | не установлен | CC-BY-NC-SA-4.0 | FLAME | нет |
| nvdiffrast | не используется | NVIDIA Source Code License (non-commercial) | — | нет без лицензии NVIDIA |
| flame-head-tracker | не установлен | MIT | тянет DECA, MICA, InsightFace, RVM (GPL-3) | фактически нет |

## Вывод

Основной путь (MHR, SAM 3D Body + DINOv3, SAM 2, COLMAP, MediaPipe, PyTorch3D, BiRefNet, FLAME 2023 Open,
VGGT-1B-Commercial) допускает коммерческое использование при соблюдении условий выше: указание авторства FLAME,
тексты SAM License и DINOv3 License при распространении весов, ограничения AUP/экспортного контроля. Некоммерческие компоненты
(SMPL-X, VGGT-1B, MICA, DECA, VHAP, nvdiffrast, flame-head-tracker) применяются только для сравнения методов и
выключаются флагом `--license-mode commercial`.

Отчёт каждого прогона перечисляет фактически использованные компоненты и их лицензии.
