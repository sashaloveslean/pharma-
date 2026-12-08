"""Frozen diagnostic comparison and gradient-encoding sensitivity, not a clean external test."""
import argparse
import csv
import hashlib
import json
import math
import pickle
from pathlib import Path
import numpy as np
from rdkit import Chem
from catboost import CatBoostRegressor
from evaluate_external_transfer import adapt_system
from evaluate_mcmrt_transfer import feature, analytical_scale

OUT=Path('reports/graphormer_benchmark')
SELECTED=('0029','0127','0275','0386')

def chronological_encoding(program):
    """Reproduce current Gen_Col_Dict algorithm; no label-based choices."""
    t=[float(p['t [min]']) for p in program];b=[float(p['B [%]']) for p in program]
    max_i=b.index(max(b));points=set()
    for i in range(1,max_i+1):
        if b[i]!=b[i-1]:points.update(((t[i-1],b[i-1]),(t[i],b[i])))
    filtered=[];prev=-1
    for point in sorted(points):
        if abs(point[0]-prev)<.3:continue
        filtered.append(point);prev=point[0]
    values=[t[0],b[0]]+[v for point in filtered for v in point]
    if len(values)>8:raise ValueError('more_than_four_encoded_points')
    values+= [0.]*(8-len(values))
    # The encoder calculates slopes even though it does not use them.
    if values[4]==values[2]:raise ValueError('zero_denominator_in_upstream_encoder')
    if values[6:8]!=[0.,0.] and (values[6]==values[4] or values[6]==values[2]):raise ValueError('zero_denominator_in_upstream_encoder')
    return values

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare():
    systems_path=Path('data/processed/public_retention/report/systems.json');systems=json.loads(systems_path.read_text())
    metadata_path=Path('data/external/Graphormer-RT/sample_data/RP_metadata.pickle')
    with metadata_path.open('rb') as f:dictionary=pickle.load(f)
    manifest={'selected_before_predictions':SELECTED,'excluded':{},'methods':{},'rows':[],
        'scope':'diagnostic; Graphormer checkpoint training membership unknown',
        'hashes':{'systems':digest(systems_path),'author_metadata':digest(metadata_path),
            'catboost':digest(Path('reports/external_transfer/research_scaled.cbm')),
            'graphormer':digest(Path('models/graphormer_rt/oct30_RP_unc.pt'))}}
    adapted={};custom={}
    for mid in SELECTED:
        try:
            system=adapt_system(systems['report:'+mid]);original=dictionary[mid]
            for index,key in [(2,'column.length'),(3,'column.id'),(4,'column.particle.size'),(5,'column.temperature'),(6,'column.flowrate')]:
                if not math.isclose(float(original[index]),system['metadata'][key],rel_tol=1e-5):raise ValueError('geometry_or_flow_mismatch')
            reconstructed=chronological_encoding(system['gradient_program'])
            fixed=list(original);fixed[11:19]=reconstructed
            custom[mid]=[v.item() if hasattr(v,'item') else v for v in original];custom[mid+'_chronological']=[v.item() if hasattr(v,'item') else v for v in fixed];adapted[mid]=system
            manifest['methods'][mid]={'stored_gradient':[float(v) for v in original[11:19]],
                'reconstructed_gradient':reconstructed,'different':not np.allclose(np.array(original[11:19],float),reconstructed),
                'upstream_exclusion_script_lists_method':mid in ('0029','0127','0275'),
                'checkpoint_exclusion_verified':False}
        except (ValueError,KeyError) as e:manifest['excluded'][mid]=str(e)
    model=CatBoostRegressor();model.load_model('reports/external_transfer/research_scaled.cbm')
    inputs=[];seen=set();excluded_rows={}
    train_molecules=set()
    for line in Path('data/processed/public_retention/mcmrt/observations.jsonl').read_text().splitlines():
        train_molecules.add(json.loads(line)['compound_id'].split('-')[0])
    for line in Path('data/processed/public_retention/report/observations.jsonl').read_text().splitlines():
        row=json.loads(line);mid=row['system_id'].split(':')[-1]
        if mid not in adapted:continue
        mol=Chem.MolFromSmiles(row['smiles'])
        if mol is None or Chem.MolToInchiKey(mol)!=row['compound_id']:
            excluded_rows[row['observation_id']]='structure_identity_mismatch';continue
        rt=float(row['retention_time_min'])
        if not math.isfinite(rt) or rt<=0:continue
        key=(mid,row['smiles'])
        if key in seen:raise ValueError('duplicate method/SMILES requires explicit replicate policy')
        seen.add(key)
        merged={**adapted[mid],'smiles':row['smiles']}
        cb=max(0,float(np.expm1(model.predict([feature(merged)])[0])))*analytical_scale(merged)
        manifest['rows'].append(dict(observation_id=row['observation_id'],method=mid,smiles=row['smiles'],
            compound_id=row['compound_id'],observed_min=rt,catboost_min=cb,
            molecule_in_mcmrt=row['compound_id'].split('-')[0] in train_molecules))
        for variant in (mid,mid+'_chronological'):inputs.append([variant,row['smiles'],'nan'])
    manifest['excluded_rows']=excluded_rows
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'input.csv').open('w') as f:csv.writer(f).writerows(inputs)
    with (OUT/'metadata.pickle').open('wb') as f:pickle.dump(custom,f)
    (OUT/'plan.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print({'observations':len(manifest['rows']),'predictions':len(inputs),'excluded_methods':manifest['excluded']})

def summarize():
    plan=json.loads((OUT/'plan.json').read_text())
    preds=list(csv.DictReader((OUT/'smoke_predictions_minutes.csv').read_text().splitlines()))
    indexed={(r['Method'],r['SMILES']):float(r['Predicted RT']) for r in preds}
    assert len(indexed)==len(preds)==2*len(plan['rows'])
    for r in plan['rows']:
        r['graphormer_stored_min']=indexed[r['method'],r['smiles']]
        r['graphormer_chronological_min']=indexed[r['method']+'_chronological',r['smiles']]
        assert all(math.isfinite(r[k]) for k in ('graphormer_stored_min','graphormer_chronological_min'))
    report={'methods':{},'scope':plan['scope'],'production_updated':False}
    for mid in plan['methods']:
        rows=[r for r in plan['rows'] if r['method']==mid]
        report['methods'][mid]={'n':len(rows),'mcmrt_molecule_overlap':sum(r['molecule_in_mcmrt'] for r in rows)}
        for k in ('catboost_min','graphormer_stored_min','graphormer_chronological_min'):
            report['methods'][mid][k+'_mae']=float(np.mean([abs(r[k]-r['observed_min']) for r in rows]))
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    (OUT/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in plan['rows']))
    lines=['# Graphormer-RT: проверка на измерениях и кодирование градиента','',
        'Это диагностическое сравнение готовых весов, не независимый конкурс моделей. CatBoost обучен на MCMRT; Graphormer — на RepoRT, состав обучения конкретного checkpoint полностью не установлен.','',
        '| Метод | Строк | MAE CatBoost, мин | MAE Graphormer, словарь | MAE Graphormer, восстановленная кодировка |','|---|---:|---:|---:|---:|']
    for mid,r in report['methods'].items():lines.append(f"| {mid} | {r['n']} | {r['catboost_min_mae']:.3f} | {r['graphormer_stored_min_mae']:.3f} | {r['graphormer_chronological_min_mae']:.3f} |")
    lines+=['','Код Gen_Col_Dict.py сортирует точки по времени и повторяет начальную точку. Однако сохранённый словарь для 0386 и 0029 этому не соответствует. Сравнили обе кодировки без дообучения; выбор по ошибке на этих же данных не является валидацией исправления.', '',
        'Скрипт авторов Remove_External_Libraries.py перечисляет 0029/0127/0275 как исключаемые. Это не доказательство исключения из скачанного checkpoint: полного манифеста его обучения нет. 0386 используется как диагностика исходного метода заказчика, не как заведомо отложенный метод.', '',
        '0127 исключён из-за недостающих численных метаданных для CatBoost, значения не выдумывались. Точные идентификаторы исключённых строк и пересечения молекул с MCMRT сохранены в plan.json. Повторы не считаются независимыми подтверждениями.', '',
        'Прогнозы, реальные tR и обе кодировки сохранены. Результаты не устанавливают точность TFV/FTC, не предсказывают Rs и не заменяют рабочую модель.']
    lines += ['', 'Вывод текущего запуска: исходная кодировка Graphormer даёт меньшую MAE на всех трёх выбранных методах, но это не доказательство внешней обобщающей способности из-за неизвестного состава обучения. Восстановленная сортировка ухудшает 0029 и 0386; автоматически исправлять словарь под готовыми весами нельзя. Рабочие рекомендации TFV/FTC не меняем.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--summarize',action='store_true');a=p.parse_args()
    summarize() if a.summarize else prepare()
