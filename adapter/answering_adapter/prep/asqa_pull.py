# Step 1 of 3 for ASQA: pulls the Wikipedia units of every page ASQA names (asqa_pull -> asqa_select -> asqa_write).
# pulls the Wikipedia units of every page ASQA names, from the same units used for mining
import glob,pickle
import pyarrow as pa,pyarrow.compute as pc,pyarrow.parquet as pq
from multiprocessing import Pool
D='/home/admin1/projects/EchoMeBetter/adapter/answering_adapter/dataset/'
rows=[]
for f in sorted(glob.glob(D+'asqa/data/*.parquet')):
    sp='heldout' if '/dev-' in f else 'train'
    rows+=[dict(r,split=sp) for r in pq.read_table(f).to_pylist()]
titles=sorted({w['title'] for r in rows for w in r['wikipages']})
def scan(f):
    t=pq.read_table(f,columns=['title']); m=pc.is_in(t['title'],value_set=pa.array(titles))
    if not pc.any(m).as_py(): return []
    return pq.read_table(f,columns=['uid','title','section','k','text']).filter(m).to_pylist()
units=[]
with Pool(8) as p:
    for u in p.imap_unordered(scan,sorted(glob.glob(D+'wikipedia_units/units-*.parquet'))): units+=u
pickle.dump({'rows':rows,'units':units},open('/home/admin1/projects/EchoMeBetter/adapter/answering_adapter/dataset/work/asqa/pulled.pkl','wb'))
print(len(rows),len(titles),len(units),len({u['title'] for u in units}))
