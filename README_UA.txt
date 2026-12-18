# CenterCNN Multitask v1

Ця експериментальна версія розширює класифікатор v3 трьома виходами:
1. клас Single / United;
2. кількість об'єктів (1–4);
3. карта ймовірностей центрів (64×64), з якої predict.py витягує координати піків.

## Дані
- 334 оригінальні матриці R0 розміром 64×64;
- `image_labels.csv` містить клас і object_count;
- `centers.csv` містить координати центрів;
- координати: X — стовпець, Y — рядок.

Перед навчанням програма перевіряє, що для кожної матриці кількість анотованих центрів відповідає object_count.

## Навчання
PowerShell з кореневої папки проєкту:
```powershell
pip install -r requirements.txt
python train.py
```

## Прогноз
```powershell
python predict.py "C:\шлях\до\матриці.csv"
```
Поріг класу можна змінити:
```powershell
python predict.py "C:\шлях\до\матриці.csv" --threshold 0.4
```

## Важливі методичні моменти
- Поділ на train/validation виконується для оригінальних матриць до augmentation.
- Обертання/віддзеркалення застосовуються лише до train.
- Координати центрів трансформуються синхронно з матрицями.
- Карта центрів формується як сукупність гаусових піків навколо анотованих координат.
- Ця версія є експериментальною. У наборі лише 3 приклади з чотирма об'єктами, тому прогноз count=4 може бути нестабільним.
- Validation набір невеликий; потрібна окрема незалежна перевірка.

## Структура
```text
CenterCNN_Multitask_v1/
  config.py
  data.py
  model.py
  train.py
  predict.py
  requirements.txt
  README_UA.txt
  data/
    R0_S64_only.zip
    image_labels.csv
    centers.csv
  models/
```

Модель зберігається у `models/multitask_v1.keras`.
