"""Download FEMA NFHL flood hazard zones (layer 28) for the Miami-Dade bounding box."""
import json, sys, time, requests
URL = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28/query"
out = sys.argv[1]
bbox = "-80.9,25.1,-80.1,25.99"
feats, off, page = [], 0, 500
while True:
    p = dict(f="geojson", where="1=1", geometry=bbox, geometryType="esriGeometryEnvelope",
             inSR=4326, spatialRel="esriSpatialRelIntersects",
             outFields="FLD_ZONE,ZONE_SUBTY,SFHA_TF,DFIRM_ID", outSR=4326,
             maxAllowableOffset=0.00005, geometryPrecision=6,
             resultOffset=off, resultRecordCount=page, returnGeometry="true")
    for k in range(8):
        try:
            r = requests.get(URL, params=p, timeout=120)
            j = r.json()
            if "features" in j: break
        except Exception as e:
            j = {}
        time.sleep(3 + 3 * k)
    else:
        sys.exit("failed at offset %d" % off)
    f = j["features"]
    feats += f
    print(off, len(f), len(feats), flush=True)
    if len(f) < page and not j.get("exceededTransferLimit"):
        break
    off += len(f)
json.dump(dict(type="FeatureCollection", features=feats), open(out, "w"))
print("done", len(feats))
