@echo off
rem Builds PyTorch3D from source for the project venv (torch cu126, RTX 30xx = sm_86).
rem Needs VS 2022 Build Tools (C++) and CUDA Toolkit 12.6.
setlocal
set ROOT=%~dp0..
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6
set CUDA_PATH=%CUDA_HOME%
set PATH=%CUDA_HOME%\bin;%PATH%
set DISTUTILS_USE_SDK=1
set FORCE_CUDA=1
set TORCH_CUDA_ARCH_LIST=8.6
set MAX_JOBS=6
set NVCC_FLAGS=-allow-unsupported-compiler
rem source archive instead of git clone (the clone breaks on unstable connections; curl retries)
if not exist "%ROOT%\third_party\pytorch3d\setup.py" (
  if exist "%ROOT%\third_party\pytorch3d" rmdir /s /q "%ROOT%\third_party\pytorch3d"
  mkdir "%ROOT%\third_party\pytorch3d"
  curl.exe -sSL --retry 5 --retry-all-errors -o "%ROOT%\third_party\pytorch3d.tar.gz" https://codeload.github.com/facebookresearch/pytorch3d/tar.gz/refs/heads/main || exit /b 1
  tar -xzf "%ROOT%\third_party\pytorch3d.tar.gz" -C "%ROOT%\third_party\pytorch3d" --strip-components=1 || exit /b 1
  del "%ROOT%\third_party\pytorch3d.tar.gz"
)
cd /d "%ROOT%\third_party\pytorch3d"
"%ROOT%\.venv\Scripts\python.exe" -m pip --version >nul 2>&1 || uv pip install --python "%ROOT%\.venv\Scripts\python.exe" pip setuptools wheel
"%ROOT%\.venv\Scripts\python.exe" -m pip install --no-build-isolation --no-deps -v . || exit /b 1
rem verify from the project root (inside the source tree Python would import the unbuilt sources)
cd /d "%ROOT%"
"%ROOT%\.venv\Scripts\python.exe" -c "import torch, pytorch3d; from pytorch3d.renderer import MeshRasterizer; from pytorch3d import _C; print('pytorch3d', pytorch3d.__version__, 'ok')"
