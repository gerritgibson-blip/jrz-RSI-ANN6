# PyInstaller spec: builds a self-contained folder  dist/pcdlm/pcdlm.exe  (one-folder mode; torch is too large for --onefile).
# Build on Windows inside the venv made by scripts\setup_windows.bat:   packaging\build_exe.bat
# The CUDA DLLs come from whichever torch build is installed (CUDA build -> GPU exe, ~3-4 GB; CPU build -> ~0.5 GB).
from PyInstaller.utils.hooks import collect_submodules

a = Analysis(
    ['pcdlm_entry.py'],
    pathex=['..'],
    hiddenimports=collect_submodules('pcdlm'),
    excludes=['tkinter', 'matplotlib', 'IPython', 'jupyter', 'pytest', 'triton'],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='pcdlm', console=True, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='pcdlm')
