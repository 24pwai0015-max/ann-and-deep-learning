"""Verify the local camera contract and class mapping using one held-out frame per class."""
import urllib.request as http
from urllib.error import HTTPError
import zipfile
import cv2
import numpy as np

origin="http://127.0.0.1:8767"
def call(data, site=origin):
    req=http.Request(origin+"/multi",data,headers={"Origin":site})
    with http.urlopen(req,timeout=30) as response:
        import json
        return json.load(response)

for body,site,expected in [(b"x",origin,400),(bytes(224*224*3),"https://example.org",403)]:
    try:
        call(body,site)
        raise AssertionError("Invalid input accepted")
    except HTTPError as exc:
        assert exc.code==expected
with zipfile.ZipFile("outputs/advanced/indoor-full.zip") as archive:
    for folder,label in [("tiles","TILE"),("wood","WOOD"),("carpet","CARPET")]:
        path=min(n for n in archive.namelist() if "/test/"+folder+"/" in n and n.endswith(".jpg"))
        a=cv2.imdecode(np.frombuffer(archive.read(path),np.uint8),1)
        result=call(cv2.resize(a,(224,224),interpolation=cv2.INTER_AREA)[:,:,::-1].tobytes())
        print(label,result)
        assert result["label"]==label and result["margin"]>=0
