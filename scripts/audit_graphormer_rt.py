"""Probe upstream method encoder without importing CUDA/fairseq or loading pickle weights."""
import ast
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import importlib.util
import numpy as np

ROOT=Path('data/external/Graphormer-RT')
OUT=Path('reports/graphormer_rt_feasibility')

def encoder(path):
    tree=ast.parse(path.read_text())
    allowed={'companies','USPs','solvs','HPLC_type','lengths'}
    nodes=[]
    for node in tree.body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id in allowed:
            ast.literal_eval(node.value);nodes.append(node)
        elif isinstance(node,ast.FunctionDef) and (node.name.startswith('one_hot_') or node.name=='featurize_column'):
            nodes.append(node)
    env={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    return env['featurize_column']

def example():
    # Synthetic method: never an experimental measurement or customer prediction.
    row=['0']*100
    row[:25]=['Thermo','L1',100,2.1,2.2,30,.2,0,'RP','h2o','meoh',0,10,4,50,17,95,25,95,3,'',90,5,10,95]
    for i in range(25,84,2):row[i]=0
    for i in range(26,84,2):row[i]=''
    row[35]=5;row[36]='mM'
    return row

def probe(path):
    fn=encoder(path);a=example();b=list(a);b[35]=10;c=list(a);c[19]=4;d=list(a);d[35]=0
    values=[fn(r,'synthetic') for r in [a,b,c,d]]
    return dict(feature_count=len(values[0]),salt_5_vs_10_identical=bool(np.array_equal(values[0],values[1])),
        pH_3_vs_4_identical=bool(np.array_equal(values[0],values[2])),salt_present_vs_absent_identical=bool(np.array_equal(values[0],values[3])),
        all_finite=all(bool(np.isfinite(v).all()) for v in values))

def run():
    result={'upstream_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        'repository':'https://github.com/HopkinsLaboratory/Graphormer-RT',
        'weights_record':'https://zenodo.org/records/15021743',
        'runtime':{'architecture':platform.machine(),'python':platform.python_version(),
                   'packages':{n:importlib.util.find_spec(n) is not None for n in ['torch','dgl','torch_geometric','fairseq']}},
        'probes':{},'neural_inference_executed':False,'production_updated':False,
        'limitations':['Author evaluation calls CUDA directly; local ARM Python 3.14 environment is not the documented Linux CUDA Python 3.9 setup.',
        'RepoRT training overlap must be checked before reporting validation metrics.',
        'The released method encoder binarizes additive amounts. Concentration optimization is not supported by this encoding.',
        'Gradient encoded by four points; custom full programs need explicit mapping and validation.',
        'Missing column selectivity parameters/t0 require documented handling, not invented measurements.',
        'Model uncertainty output is not automatically a calibrated confidence interval.']}
    for key,path in {'train':ROOT/'examples/property_prediction/RP_training_dataset/RP_loader_train.py',
                     'evaluation':ROOT/'graphormer/evaluate/rp_test/RP_loader_train.py'}.items():
        result['probes'][key]=probe(path)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Graphormer-RT: проверка пригодности','',
        'Отдельная исследовательская ветка. Репозиторий: '+result['repository'],
        'Зафиксированный commit: '+result['upstream_commit'],'',
        'Проверено исполнением функций кодирования upstream, без запуска нейросети:',
        '- Изменение pH 3 → 4 меняет признаки.',
        '- Формиат 5 → 10 мМ не меняет признаки: концентрация превращается в наличие/отсутствие.',
        '- Добавление соли вместо её отсутствия меняет признаки.', '',
        'Полноценный прогноз не выполнен. Авторский код оценки требует CUDA; локально ARM, Python 3.14 и отсутствуют torch/DGL/fairseq. Зависимости рабочего проекта не менялись.', '',
        'Следующий запуск: отдельная Linux/NVIDIA-среда; проверить версии зависимостей из Dockerfile, подключить RP checkpoint и сначала воспроизвести авторский пример. Затем сверить масштаб выхода (в авторском evaluator умножение на 1000) и формат четырёх точек градиента.', '',
        'Сравнивать с CatBoost только после аудита пересечения с RepoRT. TFV/FTC без реальных измерений — демонстрация, не тест точности. Существующие рекомендации заказчику не изменены.', '',
        'Это специализированная хроматографическая модель, не клиническая медицинская модель. Она заслуживает проверки, но не даёт автоматического решения задачи концентраций буфера.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':run()
