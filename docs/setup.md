# Установка на новой машине

Репозиторий содержит только код и документацию. Веса нейросетей, модели тела и головы, сторонний код со своими
лицензиями, видео и мерки людей, результаты (`models/`, `third_party/`, `subjects/<id>/`, `work/`, `output/`) в git
не входят — их ставят по этой инструкции. Лицензии всех компонентов — [licenses.md](licenses.md).

## 1. Что нужно

- Windows 10/11, Python 3.11, [uv](https://docs.astral.sh/uv/).
- Видеокарта NVIDIA (проверено на RTX 30xx, 12 ГБ). На процессоре часть этапов работает, но очень медленно.
- Для сборки PyTorch3D: Visual Studio 2022 Build Tools (C++) и CUDA Toolkit 12.6:

```powershell
winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

```powershell
winget install Nvidia.CUDA --version 12.6
```

## 2. Окружение Python

```powershell
uv venv --python 3.11 .venv
```

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-torch.txt
```

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

## 3. Сторонний код (`third_party/`)

| Папка | Источник | Версия | Лицензия | Как подключается |
|---|---|---|---|---|
| `third_party/MHR` | github.com/facebookresearch/MHR | `eaa6b64` | Apache-2.0 | через `sys.path`, чистый PyTorch (`mhr.MHR`), PyMomentum не нужен |
| `third_party/sam-3d-body` | github.com/facebookresearch/sam-3d-body | `b5c765a` | SAM License | через `sys.path` (`avatar/s3d.py`) |
| `third_party/dinov3` | github.com/facebookresearch/dinov3 (архив ветки main) | 07.12.2026 | DINOv3 License | только код бэкбона SAM 3D Body, грузится локально, без `torch.hub` |
| `third_party/vggt` | github.com/facebookresearch/vggt | `a288dd0` | VGGT License | `pip install -e` |
| `third_party/sam2` | github.com/facebookresearch/sam2 | `2b90b9f` | Apache-2.0 | для этапа масок SAM 2 |
| `third_party/pytorch3d` | github.com/facebookresearch/pytorch3d (архив ветки main) | 0.7.9 | BSD-3-Clause | сборка из исходников `tools\build_pytorch3d.cmd` |

```powershell
git clone https://github.com/facebookresearch/MHR third_party/MHR; git -C third_party/MHR checkout eaa6b64
```

```powershell
git clone https://github.com/facebookresearch/sam-3d-body third_party/sam-3d-body; git -C third_party/sam-3d-body checkout b5c765a
```

```powershell
git clone https://github.com/facebookresearch/vggt third_party/vggt; git -C third_party/vggt checkout a288dd0; uv pip install --python .venv\Scripts\python.exe --no-deps -e third_party/vggt
```

```powershell
git clone https://github.com/facebookresearch/sam2 third_party/sam2; git -C third_party/sam2 checkout 2b90b9f
```

```powershell
New-Item -ItemType Directory -Force third_party/dinov3 | Out-Null; curl.exe -sSL --retry 5 -o third_party/dinov3.tar.gz https://codeload.github.com/facebookresearch/dinov3/tar.gz/refs/heads/main; tar -xzf third_party/dinov3.tar.gz -C third_party/dinov3 --strip-components=1; Remove-Item third_party/dinov3.tar.gz
```

PyTorch3D (скрипт сам скачает исходники; в нём `TORCH_CUDA_ARCH_LIST=8.6` — для RTX 30xx, для другой видеокарты
поменяйте на её compute capability):

```powershell
cmd /c tools\build_pytorch3d.cmd
```

## 4. Модели (`models/`)

### 4.1. Без регистрации

| Файл в `models/` | Откуда | Лицензия |
|---|---|---|
| `pose.task` | MediaPipe Pose Landmarker lite | Apache-2.0 |
| `pose_heavy.task` | MediaPipe Pose Landmarker heavy | Apache-2.0 |
| `face.task` | MediaPipe Face Landmarker | Apache-2.0 |
| `selfie_multiclass.tflite` | MediaPipe Image Segmenter, selfie multiclass 256×256 | Apache-2.0 |
| `hair_segmenter.tflite` | MediaPipe Image Segmenter, hair | Apache-2.0 |
| `birefnet.onnx` | BiRefNet, ONNX из релизов github.com/ZhengPeng7/BiRefNet | MIT |
| `mhr/assets/{lod1.npz, rig.npz, LICENSE.txt}` | релиз MHR: `mhr-assets-v1-lod1.zip`, `mhr-assets-v1-common.zip` | Apache-2.0 |
| `sam2/sam2.1_hiera_base_plus.pt`, `sam2/sam2.1_hiera_large.pt` | SAM 2.1 | Apache-2.0 |
| `vggt/VGGT-1B/model.pt` | Hugging Face `facebook/VGGT-1B` | CC-BY-NC-4.0, только для сравнения методов |

```powershell
$mp = "https://storage.googleapis.com/mediapipe-models"
curl.exe -sSL --retry 5 -o models/pose.task "$mp/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
curl.exe -sSL --retry 5 -o models/pose_heavy.task "$mp/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
curl.exe -sSL --retry 5 -o models/face.task "$mp/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
curl.exe -sSL --retry 5 -o models/selfie_multiclass.tflite "$mp/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite"
curl.exe -sSL --retry 5 -o models/hair_segmenter.tflite "$mp/image_segmenter/hair_segmenter/float32/1/hair_segmenter.tflite"
```

```powershell
New-Item -ItemType Directory -Force models/mhr/assets | Out-Null
foreach ($z in "mhr-assets-v1-lod1.zip", "mhr-assets-v1-common.zip") { curl.exe -sSL --retry 5 -o "models/mhr/$z" "https://github.com/facebookresearch/MHR/releases/latest/download/$z"; Expand-Archive -Force "models/mhr/$z" models/mhr/assets }
```

```powershell
New-Item -ItemType Directory -Force models/sam2 | Out-Null
foreach ($f in "sam2.1_hiera_base_plus.pt", "sam2.1_hiera_large.pt") { curl.exe -sSL --retry 5 -o "models/sam2/$f" "https://dl.fbaipublicfiles.com/segment_anything_2/092824/$f" }
```

```powershell
.venv\Scripts\hf.exe download facebook/VGGT-1B model.pt --local-dir models/vggt/VGGT-1B
```

`birefnet.onnx` скачивается вручную со страницы релизов BiRefNet; имя релизного файла, который использовался,
не записано — сверяйте по размеру (224 005 088 байт) и SHA-256 из таблицы в п. 4.4.

### 4.2. Hugging Face, доступ по запросу

1. Войдите на huggingface.co и нажмите «Request access» на страницах `facebook/sam-3d-body-dinov3`,
   `facebook/sam-3d-body-vith`, `facebook/VGGT-1B-Commercial`.
2. Войдите в своём терминале (токен вводите сами, в файлы проекта его не записывайте):

```powershell
.venv\Scripts\hf.exe auth login
```

3. Скачайте веса (пути — те, которые ждёт код):

```powershell
.venv\Scripts\hf.exe download facebook/sam-3d-body-dinov3 model.ckpt model_config.yaml LICENSE --local-dir models/sam3dbody/dinov3
```

```powershell
.venv\Scripts\hf.exe download facebook/sam-3d-body-vith model.ckpt model_config.yaml LICENSE --local-dir "models/SAM 3D body"
```

```powershell
.venv\Scripts\hf.exe download facebook/VGGT-1B-Commercial vggt_1B_commercial.pt LICENSE --local-dir "models/SAM 3D body"
```

| Файл | Назначение | Лицензия |
|---|---|---|
| `models/sam3dbody/dinov3/model.ckpt` + `model_config.yaml` | SAM 3D Body, основной вариант (`avatar/s3d.py`, `--variant dinov3`) | SAM License |
| `models/SAM 3D body/model.ckpt` + `model_config.yaml` | SAM 3D Body ViT-H, для сравнения (`--variant vith`) | SAM License |
| `models/SAM 3D body/vggt_1B_commercial.pt` | камеры и глубины VGGT по умолчанию (`avatar/cams/vggt.py`) | VGGT License + AUP |

`assets/mhr_model.pt` из репозиториев SAM 3D Body не нужен: MHR берётся из `third_party/MHR` и `models/mhr/assets`.

### 4.3. С регистрацией на сайтах MPI-IS

| Файл | Откуда | Лицензия | Зачем |
|---|---|---|---|
| `models/flame/flame2023_Open.pkl` | flame.is.tue.mpg.de → FLAME 2023 Open | CC-BY-4.0 (указывать авторство) | приор формы головы (`avatar/headmodel/flame.py`) |
| `models/flame/FLAME_masks.pkl` | flame.is.tue.mpg.de → FLAME Vertex Masks | условия сайта FLAME | области лицо/уши/скальп/шея |
| `models/flame/mp_embedding/mediapipe_landmark_embedding.npz` | flame.is.tue.mpg.de → MediaPipe landmark embedding | условия сайта FLAME | 105 точек MediaPipe на FLAME |
| `models/SMPLX_NEUTRAL_2020.npz` | smpl-x.is.tue.mpg.de → SMPL-X 2020 (npz) | только некоммерческое | шаблон тела версии 2 (`run_avatar.py`) и эталон B0/H0 для сравнения |

Архивы с сайтов распакуйте так, чтобы файлы легли по путям из таблицы. FLAME 2020 (`generic_model.pkl`) нужен
только для сравнения с DECA/MICA и пока не используется.

### 4.4. Проверка файлов

```powershell
Get-ChildItem models -Recurse -File -Include *.pt,*.ckpt,*.onnx,*.task,*.tflite,*.pkl,*.npz | Get-FileHash -Algorithm SHA256 | Format-Table Hash, Path -AutoSize
```

| Файл | SHA-256 |
|---|---|
| `sam3dbody/dinov3/model.ckpt` | `b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf` |
| `SAM 3D body/model.ckpt` (ViT-H) | `3b1cb897f4bbd977bf81cbb0b30780a9582681ac642ee112865790ceb4d66056` |
| `SAM 3D body/vggt_1B_commercial.pt` | `1f941e207ab8734121f1fe5dbdac50061d4560e1fed13fecd561895b72690a4a` |
| `vggt/VGGT-1B/model.pt` | `d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0` |
| `birefnet.onnx` | `5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333` |
| `pose.task` | `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a` |
| `pose_heavy.task` | `64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b` |
| `face.task` | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| `selfie_multiclass.tflite` | `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0` |
| `hair_segmenter.tflite` | `2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84` |
| `mhr/assets/lod1.npz` | `c49cbd7cb05938c9c650b8f52a267769b23eb3a901c4eba272a66336eedebef4` |
| `mhr/assets/rig.npz` | `58edb549bda280c0f42a991b5d7f623cf5193c95afc524b252bf0c546de276b7` |
| `sam2/sam2.1_hiera_base_plus.pt` | `a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5` |
| `sam2/sam2.1_hiera_large.pt` | `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` |
| `flame/flame2023_Open.pkl` | `e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623` |
| `flame/FLAME_masks.pkl` | `ccefbe1ac0774ff78c68caf2c627b4abc067a6555ebeb0be5d5b0812366ab492` |
| `flame/mp_embedding/mediapipe_landmark_embedding.npz` | `8863363013fc6fe3752d4318ea02a1784970200616a54b785920cdd0568816fc` |
| `SMPLX_NEUTRAL_2020.npz` | `bdf06146e27d92022fe5dadad3b9203373f6879eca8e4d8235359ee3ec6a5a74` |

Хеши MediaPipe, BiRefNet, SAM 2, FLAME и SMPL-X сняты с файлов, на которых проверен проект; если источник выпустит
новую версию файла, хеш изменится — это не ошибка, но результаты могут немного отличаться.

## 5. Данные человека

Видео и мерки в репозиторий не входят. Скопируйте шаблон `subjects/example/subject.yaml` в `subjects/<id>/subject.yaml`
и впишите пол, мерки и пути к видео — папка `subjects/<id>/` остаётся только на этом компьютере. Промежуточные данные
(`work/`) и результаты (`output/`) содержат изображения человека и тоже не выкладываются.

## 6. Проверка установки

```powershell
.venv\Scripts\python.exe -X utf8 -m avatar.measure --selftest
```

```powershell
.venv\Scripts\python.exe -X utf8 -c "import torch, pytorch3d, pycolmap, mediapipe, vggt; from pytorch3d import _C; print(torch.__version__, torch.cuda.is_available())"
```
