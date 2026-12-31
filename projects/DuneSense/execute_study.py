"""Execute the exact notebook code cells in a single Python namespace and capture outputs."""
import io,contextlib,base64,json,sys,traceback
from pathlib import Path
from time import time_ns
cells=[]
env={"__name__":"__main__"}
for i,cell in enumerate(Path("final_study.py").read_text(encoding="utf8").split("# %%")[1:]):
    kind,src=cell.split("\n",1)
    entry=dict(cell_type="markdown" if kind.strip()=="md" else "code",id=f"part-{i}",metadata={},source=src.strip().splitlines(True))
    cells.append(entry)
    if entry["cell_type"]=="code":
        print("Cell",i,flush=True)
        start=time_ns()
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(src,f"cell-{i}","exec"),env)
        print(buf.getvalue()[:1400],flush=True)
        outs=[dict(output_type="stream",name="stdout",text=buf.getvalue().splitlines(True))]
        for f in sorted(Path("outputs/final").glob("*.png")):
            if f.stat().st_mtime_ns>=start-10000000:
                outs.append(dict(output_type="display_data",metadata={},data={"image/png":base64.b64encode(f.read_bytes()).decode(),"text/plain":[f.name]}))
        entry.update(execution_count=sum(c["cell_type"]=="code" for c in cells),outputs=outs)
Path("DuneSense.ipynb").write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":dict(name="python3",language="python",display_name="Python 3")},cells=cells),indent=1),encoding="utf8")
