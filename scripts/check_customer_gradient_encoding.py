"""Controlled gradient-only intervention for TFV/FTC, with frozen weights."""
import argparse
import csv
import json
import pickle
from pathlib import Path
import numpy as np
from audit_graphormer_rt import encoder
from benchmark_graphormer_rt import chronological_encoding, digest

OUT=Path('reports/customer_gradient_encoding')
UP=Path('data/external/Graphormer-RT')

def prepare():
    base=json.loads(Path('reports/customer_pair_check/result.json').read_text())
    with (UP/'sample_data/RP_metadata.pickle').open('rb') as f: original=pickle.load(f)['0386']
    original=[v.item() if hasattr(v,'item') else v for v in original]
    revised=list(original);revised[11:19]=chronological_encoding(base['gradient_program'])
    changed=[i for i,(a,b) in enumerate(zip(original,revised)) if str(a)!=str(b)]
    assert original[:11]==revised[:11] and original[19:]==revised[19:]
    enc=encoder(UP/'graphormer/evaluate/rp_test/RP_loader_train.py')
    vectors=[enc(v,'0386') for v in (original,revised)]
    diff=np.flatnonzero(vectors[0]!=vectors[1]).tolist()
    # 60 categorical fields then float fields: diameter, size, start B, t1, B1, t2, B2, t3, B3...
    assert set(diff).issubset(set(range(63,69)))
    train_enc=encoder(UP/'examples/property_prediction/RP_training_dataset/RP_loader_train.py')
    for vector,method in zip(vectors,(original,revised)):
        np.testing.assert_array_equal(vector,train_enc(method,'0386'))
    metadata={'0386':original,'0386_gradient_rebuilt':revised}
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'metadata.pickle').open('wb') as f:pickle.dump(metadata,f)
    with (OUT/'input.csv').open('w') as f:
        writer=csv.writer(f)
        for method in metadata:
            for r in base['predictions']:writer.writerow([method,r['smiles'],'nan'])
    plan={'changed_metadata_positions':changed,'changed_encoded_feature_positions':diff,
        'original_vector':vectors[0].tolist(),'rebuilt_vector':vectors[1].tolist(),
        'original_gradient_slots':original[11:19],'rebuilt_gradient_slots':revised[11:19],
        'only_gradient_changed':True,'training_and_evaluation_encoders_equal':True,
        'checkpoint_sha256':digest(Path('models/graphormer_rt/oct30_RP_unc.pt')),
        'targets':base['predictions'],'scope':'controlled input intervention; not experimental validation',
        'loader_order':'positional read, no sorting in featurize_column',
        'reference_algorithm':'Gen_Col_Dict.py sorts inflections, prepends initial point, pads to four slots; wash omitted'}
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('Encoded feature differences:',diff)

def summarize():
    p=json.loads((OUT/'plan.json').read_text())
    assert p['checkpoint_sha256']==digest(Path('models/graphormer_rt/oct30_RP_unc.pt'))
    rows=list(csv.DictReader((OUT/'smoke_predictions_minutes.csv').read_text().splitlines()))
    index={(r['Method'],r['SMILES']):float(r['Predicted RT']) for r in rows}
    assert len(index)==len(rows)==4
    saved=json.loads(Path('reports/graphormer_customer_pair/comparison.json').read_text())
    old={r['name']:r['graphormer_tr_min'] for r in saved['predictions']}
    result=[]
    for target in p['targets']:
        a=index['0386',target['smiles']];b=index['0386_gradient_rebuilt',target['smiles']]
        assert np.isfinite([a,b]).all()
        assert abs(a-old[target['name']])<1e-4, 'Original prediction failed to reproduce'
        result.append(dict(name=target['name'],original_min=a,rebuilt_min=b,shift_min=b-a))
    delta0=result[0]['original_min']-result[1]['original_min']
    delta1=result[0]['rebuilt_min']-result[1]['rebuilt_min']
    output=dict(predictions=result,original_TFV_minus_FTC_min=delta0,rebuilt_TFV_minus_FTC_min=delta1,
        order_sign_changed=bool(np.sign(delta0)!=np.sign(delta1)),only_gradient_changed=True,
        original_predictions_reproduced=True,production_updated=False,accuracy_evaluable=False)
    (OUT/'result.json').write_text(json.dumps(output,indent=2)+'\n')
    lines=['# TFV/FTC: изменение только кодировки градиента','',
        'Загрузчик читает временные позиции напрямую, не сортирует их. Неупорядоченность присутствует в итоговом векторе, а не только в отображении словаря. Восстановление выполнено по текущему Gen_Col_Dict.py авторов; это не гарантия соответствия исторической подготовке весов.', '',
        'Исходные слоты: (0,10), (17,95), (4,50), (0,10). Восстановленные: (0,10), (0,10), (4,50), (17,95). Первая пара задаёт начальное состояние; её повтор предусмотрен авторским алгоритмом. Промывка/возврат не входят в этот формат.', '',
        'Веса, SMILES, pH, фазы, поток, температура, характеристики колонки, t0 и seed не изменены. Совпадение признаков обучения/оценки проверено. Отличаются только позиции градиента '+str(p['changed_encoded_feature_positions'])+'. Старый прогноз воспроизведён.', '',
        '| Вещество | Исходная кодировка, мин | Восстановленная, мин | Сдвиг, мин |','|---|---:|---:|---:|']
    for r in result:lines.append(f"| {r['name']} | {r['original_min']:.4f} | {r['rebuilt_min']:.4f} | {r['shift_min']:+.4f} |")
    lines+=['',f'Разность tR(TFV) − tR(FTC): {delta0:+.4f} → {delta1:+.4f} мин. Смена знака: {output["order_sign_changed"]}.', '',
        'Изменение прогнозов показывает чувствительность к кодировке. Без измерений TFV/FTC нельзя объявить восстановленный вариант более точным. По прежней диагностике на измерениях сортировка местами ухудшала результат; поэтому рабочий словарь не заменён.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(output,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--summarize',action='store_true');a=p.parse_args()
    summarize() if a.summarize else prepare()
