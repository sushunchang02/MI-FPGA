import csv
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'results/board'
def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

for ref in read('summary'):
    m=ref['method']
    for source in ('epochs','transport'):
        rows=read(m+'_'+source)
        for k in ('steps','cycles','state_reads','state_writes','weight_writes','residue_writes','rail_J','power_valid'):
            assert abs(sum(float(row[k]) for row in rows)-float(ref[k]))<1e-6, (m,k)
    assert int(ref['steps'])==int(ref['power_valid'])==128000
    writes=int(ref['weight_writes'])+int(ref['residue_writes'])
    seconds=int(ref['cycles'])/125e6
    energy=float(ref['rail_J'])
    print(f'{m}: {writes:,} synaptic writes, {seconds/60:.2f} min, VCCINT {energy:.2f} J ({1000*energy/128000:.2f} mJ/step)')
