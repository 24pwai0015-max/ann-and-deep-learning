"""Create a portable course archive with an explicit allowlist."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib,shutil,json
base=Path('outputs/final')
dest=Path('outputs/Submission-224')
dest.mkdir(parents=True,exist_ok=True)
files=set()
for pattern in ['FINAL.md','DuneSense.ipynb','final_study.py','execute_study.py','config.py','datasets_real.py','fetch*.py',
                'requirements*.txt','models/*.py','analytics/*.py','controller/*.py','sim/*.py','demo/*.py','tests/*.py',
                'casa_autonoma/*.*','casa_autonoma/vendor/*','data/raw/robobatt_?.bin','data/raw/00_README_ROBOBATT.md',
                'data/processed/indoor.*','outputs/optimization/architectures/*.csv','outputs/optimization/architectures/mlp_residual_44.keras',
                'outputs/optimization/architectures/cnn_selection.json','outputs/optimization/architectures/mlp_selection.json',
                'outputs/indoor/extended.keras','outputs/indoor/*.json','outputs/casa_autonoma/floor-*','outputs/casa_autonoma/keras.json',
                'outputs/final/*.json','outputs/final/*.csv','outputs/final/*.keras','outputs/final/data.png','outputs/final/learning.png',
                'outputs/final/mistakes.png','outputs/final/errors.png','outputs/final/transfer.png',
                'transfer_study.py','outputs/advanced/*.json','outputs/advanced/MobileNetV2_normal.npz',
                'outputs/advanced/heldout.npz','outputs/advanced/DuneSense224.keras']:
    files.update(f for f in Path('.').glob(pattern) if f.is_file() and not f.name.startswith('.'))
for suffix in ('pdf','pptx'):
    f=next(base.glob('DuneSense *.'+suffix))
    shutil.copyfile(f,dest/f.name)
bundle=dest/'DuneSense Code Models and Notebook.zip'
with ZipFile(bundle,'w',ZIP_DEFLATED) as z:
    for f in sorted(files):z.write(f,'DuneSense/'+str(f).replace(chr(92),'/'))
with ZipFile(bundle) as z:
    assert z.testzip() is None
    for f in files:
        assert z.read('DuneSense/'+f.as_posix())==f.read_bytes()
    import tempfile
    root=Path(tempfile.mkdtemp(dir=base.resolve()))
    z.extractall(root)
print(len(files),bundle.stat().st_size)
print(root/'DuneSense')
for f in dest.iterdir(): print(f.name,hashlib.sha256(f.read_bytes()).hexdigest()[:12])
