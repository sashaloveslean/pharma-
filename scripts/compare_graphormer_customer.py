"""Compare predictions, never score accuracy without experimental targets."""
import csv
import hashlib
import json
import math
from pathlib import Path

OUT=Path('reports/graphormer_customer_pair')

def main():
    prior=json.loads(Path('reports/customer_pair_check/result.json').read_text())
    model=Path(prior['model'])
    assert hashlib.sha256(model.read_bytes()).hexdigest()==prior['model_sha256']
    data=list(csv.DictReader((OUT/'smoke_predictions_minutes.csv').read_text().splitlines()))
    assert len(data)==2 and all(r['Method']=='0386' and 'True RT' not in r for r in data)
    bysmiles={r['SMILES']:r for r in data};result=[]
    for old in prior['predictions']:
        row=bysmiles[old['smiles']];p=float(row['Predicted RT']);std=float(row['STD'])
        assert math.isfinite(p) and math.isfinite(std)
        result.append(dict(name=old['name'],inchikey=old['inchikey'],catboost_tr_min=old['predicted_tr_min'],
            graphormer_tr_min=p,graphormer_raw_STD_min=std,experimental_tr_min=None))
    output=dict(method='report:0386',predictions=result,
        elution_order_disagrees=(result[0]['catboost_tr_min']<result[1]['catboost_tr_min'])!=(result[0]['graphormer_tr_min']<result[1]['graphormer_tr_min']),
        graphormer_gap_min=abs(result[0]['graphormer_tr_min']-result[1]['graphormer_tr_min']),
        catboost_gap_min=prior['predicted_delta_tr_min'],accuracy_evaluable=False,Rs=None,
        graphormer_checkpoint_sha256=hashlib.sha256(Path('models/graphormer_rt/oct30_RP_unc.pt').read_bytes()).hexdigest(),
        production_updated=False,confidence_intervals_calibrated=False)
    (OUT/'comparison.json').write_text(json.dumps(output,indent=2)+'\n')
    lines=['# TFV/FTC: Graphormer-RT против сохранённого CatBoost','',
        'Исследовательский прогноз для исходного метода 0386. Acclaim RSLC 120 C18, 100 × 2,1 мм, 2,2 мкм; 30 °C; 0,2 мл/мин; вода/метанол с 0,1% муравьиной кислоты. Буферные варианты здесь не рассчитывались.','',
        '| Вещество | CatBoost, мин | Graphormer-RT, мин | Сырой STD Graphormer, мин |','|---|---:|---:|---:|']
    for r in result:lines.append(f"| {r['name']} | {r['catboost_tr_min']:.3f} | {r['graphormer_tr_min']:.3f} | {r['graphormer_raw_STD_min']:.3f} |")
    lines+=['','Модели предсказывают разный порядок выхода. Это расхождение прогнозов, не сравнение точности: экспериментальных tR TFV/FTC для этого метода нет. STD не калиброван как доверительный интервал. Разница времён не является Rs.','',
        'Graphormer использует сохранённую запись 0386 авторов: точки (0,10), (17,95), (4,50), (0,10). Это сжатая кодировка с неупорядоченными временными точками, не вся программа прибора. Она намеренно сохранена без сортировки, чтобы не менять соглашение обученной модели. CatBoost получает полную программу; сравнение не является контролируемым тестом архитектур.','',
        't0=1,1025 мин и pH A/B=2,6 взяты из метаданных авторов/RepoRT; это не новые измерения на приборе заказчика. Нулевые отсутствующие характеристики колонки оставлены как в словаре авторов. Составы и размеры сверены, личности TFV (не TDF/TAF) и FTC проверены по InChIKey.','',
        'Метод 0386 присутствует в словаре авторов. Его присутствие в обучении конкретных весов не установлено, независимость от RepoRT не заявляется. CatBoost взят из сохранённого результата; контрольная сумма его модели проверена.','',
        'Запуск CPU: около 6,5 с на две молекулы. Выход без экспериментальных меток; фиктивные MAE/RMSE не вычисляются. Рабочая модель и рекомендации не заменены.','',
        'Далее: аудит алгоритма кодирования градиентов и оценка на сопоставимых измерениях с проверкой пересечения обучающих наборов. До этого нельзя объявить Graphormer более точным или выбрать метод по этим двум прогнозам.','',
        'Повторение:','```sh','.venv/bin/python scripts/prepare_graphormer_customer.py','.venv/bin/python scripts/run_graphormer_cpu.py --input reports/graphormer_customer_pair/input.csv --out reports/graphormer_customer_pair --predict-only','.venv/bin/python scripts/compare_graphormer_customer.py','```']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(output,indent=2))

if __name__=='__main__':main()
