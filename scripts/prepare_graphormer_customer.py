"""Prepare verified TFV/FTC identities with the unchanged upstream method encoding."""
import csv
import hashlib
import math
import json
import pickle
from pathlib import Path
from rdkit import Chem

OUT=Path('reports/graphormer_customer_pair')

def main():
    base=json.loads(Path('reports/customer_pair_check/result.json').read_text())
    source=Path('data/external/Graphormer-RT/sample_data/RP_metadata.pickle')
    with source.open('rb') as f: method=pickle.load(f)['0386']
    expected=['Thermo','L1',100,2.1,2.2,30,.2]
    assert method[:2]==expected[:2]
    assert all(math.isclose(float(v),e,rel_tol=1e-6) for v,e in zip(method[2:7],expected[2:]))
    assert method[9:11]==['h2o','meoh']
    assert float(method[25])==.1 and method[26]=='%'
    assert float(method[55])==.1 and method[56]=='%'
    expected_keys={'tenofovir':'SGOIRFVFHAKUTI-ZCFIWIBFSA-N','emtricitabine':'XQSPYNMVSIKCOC-NTSWFWBYSA-N'}
    records=[]
    for r in base['predictions']:
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(r['smiles']))==expected_keys[r['name']]==r['inchikey']
        records.append(['0386',r['smiles'],'nan'])
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'input.csv').open('w') as f:csv.writer(f).writerows(records)
    provenance=dict(method_id='0386',metadata_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        upstream_method_vector=[v.item() if hasattr(v,"item") else v for v in method],full_source_gradient=base['gradient_program'],
        encoded_gradient_pairs=[[float(method[i]),float(method[i+1])] for i in (11,13,15,17)],
        column_t0_input=float(method[7]),column_t0_provenance='RepoRT/upstream metadata; not measured on customer instrument',
        pH_inputs=[float(method[19]),float(method[20])],pH_provenance='source values preserved, not newly measured',
        missing_column_descriptors='upstream zeros preserved; missingness not resolved',
        encoding_policy='unchanged author dictionary, including nonchronological gradient-point order',
        experimental_tr_available=False,placeholder_label='NaN, excluded from accuracy metrics',
        training_overlap='0386 present in upstream method dictionary; actual checkpoint training membership not established',
        comparison_scope='same source method; different model feature encodings and training corpora',
        catboost_reference=base['predictions'],catboost_model_sha256=base['model_sha256'])
    (OUT/'input_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')

if __name__=='__main__':main()
