"""Optional independent check of all map positions from geography only."""
import sys,csv,hashlib,json
from pathlib import Path
from pyproj import Geod
import numpy as np
from draw_map import load

def audit(src):
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    assert digest=='b22afa5a702b4683bb8b7eb806a7c8521407d599c97aaceaea39548cfd3f041c'
    with src.open() as f:geo=list(csv.DictReader(f))
    G=Geod(a=6371008.8,b=6371008.8)
    result={'geography_sha256':digest,'radius_km':6371.0088}
    for st,(points,bands,t) in load().items():
        rows=sorted([r for r in geo if r['state']==st],key=lambda r:r['id'])
        assert len(rows)==len(points)
        lon,lat=np.array([[float(row[k]) for k in ['lon','lat']] for row in rows]).T
        def inv(x,y):
            return G.inv(np.full_like(lon,x),np.full_like(lat,y),lon,lat)
        i=inv((lon.min()+lon.max())/2,(lat.min()+lat.max())/2)[2].argmin()
        assert rows[i]['id']==t['origin']
        az,_,d=inv(lon[i],lat[i])
        fresh=np.column_stack((d*np.sin(np.deg2rad(az)),d*np.cos(np.deg2rad(az))))
        err=abs(fresh-1000*points).max()
        assert err<.5
        rebuilt=(d>=100000).astype(int)+(d>=300000).astype(int)
        rebuilt[i]=-1
        assert (rebuilt==bands).all()
        result[st]=dict(n=len(rows),origin=t['origin'],max_error_axis_m=float(err),band_differences=int((rebuilt!=bands).sum()))
    return result
if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
