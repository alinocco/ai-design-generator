# Предметы и просмотрщик 3D

Подробный 3D-вид в студии строит браузер на Three.js. Модели мебели взяты из библиотеки
проектов [floorplan-3d](https://github.com/wy51ai/floorplan-3d) и
[kvartira-3d](https://github.com/Sanexxxx777/kvartira-3d) (лицензия MIT, текст в начале
`src/aidesign/render/viewer/furniture.js`). Из этих проектов взяты только модели, материалы
и полы, интерфейс и формат данных у нас свои.

![Ракурсы просмотрщика: общий вид, кухня и гостиная изнутри, ночь](img/viewer_3d.jpg)

## Как устроено

```
План + расстановка (солвер)
  → geometry/kitchen.py   мойка, плита, рабочие поверхности, верхние шкафы, вытяжка
  → geometry/decor.py     Декоратор: стулья, ковры, шторы, свет, растения…
  → render/viewer.py      scene_payload(): стены с проёмами, полы по типу комнаты, предметы → JSON
  → viewer/viewer.js      сцена: тени, тональная компрессия ACES, отражения окружения, день и ночь
  → viewer/furniture.js   buildFurniture(): 67 типов моделей
```

- **Солвер** ставит то, что занимает пол и требует подходов: кровать, шкаф, диван, гарнитур.
  Эти предметы есть в расстановке, их можно двигать, закреплять и убирать правками.
- **Декоратор** работает после солвера и ничего не двигает. Он добавляет предметы, которые
  зависят от уже стоящих, и только на свободное место: внутри комнаты, не на мебели и не в
  створке двери. В расстановку декор не записывается, поэтому не мешает Критику и всегда
  соответствует текущей версии.
- **Просмотрщик** берёт данные из `scene_payload()` и сопоставляет наши типы с моделями
  библиотеки. Three.js загружается с jsDelivr, поэтому для подробного вида нужен интернет.
  Схематичный вид Plotly и выгрузка GLB работают по-прежнему.

Кнопки: «Ночь» (включаются потолочные и подвесные светильники), «Срез стен» (стены до 1,2 м,
потолок скрыт), «Вид сверху», «Изнутри» (взгляд из угла комнаты на высоте 1,6 м).

## Разбор 67 типов библиотеки

| Группа | Типы библиотеки | Как используем |
|---|---|---|
| Уже есть в каталоге | bed, sofa, armchair, nightstand, wardrobe, desk, bookshelf, tvstand, table, fridge, toilet, vanity, shower, bathtub, washer, island | Модель для нашего предмета (таблица ниже) |
| Кухня | counter, ksink, stove, floatcab, dishwasher, ovencol, tallcab | Гарнитур собирается из counter + ksink + stove по модулям `kitchen.py`, верхние шкафы — floatcab. Посудомойка и колонна духовки — кандидаты в модули гарнитура |
| Новое в каталоге | drawers, cabinet, shoecab | Комод (спальня от 14 м²), буфет (гостиная от 18 м²), обувница (прихожая от 3,5 м²). Ставит солвер с низким приоритетом: только если осталось место |
| Декоратор | chair, barstool, officechair, coffeetable, rug, floorlamp, plant, curtain, art, mirror, towelrail, tv, sidetable | Стулья вокруг стола, барные стулья у стойки, кресло у рабочего стола, столик и ковёр у дивана, шторы, картины, зеркало, полотенцесушитель |
| Свет (viewer.js) | потолочный светильник, подвес | Свой код: в каждой комнате > 2 м² и над обеденным столом. Ночью светят |
| Кандидаты | cornersofa, roundtable, dresser (туалетный столик), sidetable, hooks, acwall, aircon, hang1/hang2, oshelf | Угловой диван и круглый стол — альтернативы в каталоге; кондиционер — на этап B (инженерия); штанги и полки — для гардеробной |
| Не берём | piano, treadmill, crib, beanbag, baycushion, gbox, glassblock, niche, roundcab, chest, topbox, washdry, dryer, waterheater, boiler, epanel, purifier, rainshower, odesk | Частные случаи конкретной квартиры или элементы отделки, которых нет в нашем распознавании |

## Сопоставление нашего каталога с моделями

| Наш тип | Модель | Наш тип | Модель |
|---|---|---|---|
| bed_double, bed_single | bed | kitchen_run, kitchen_corner | counter + ksink + stove + floatcab |
| nightstand | nightstand | bar_counter, kitchen_island | island |
| wardrobe, hall_wardrobe | wardrobe | fridge | fridge |
| desk | desk | dining_table | table |
| sofa | sofa | bathtub / shower | bathtub / shower |
| armchair | armchair | toilet | toilet |
| tv_stand | tvstand (+ tv на стене от Декоратора) | sink | vanity |
| bookcase | bookshelf | washer | washer |
| dresser | drawers | sideboard | cabinet |
| shoe_cabinet | shoecab | | |

Полы по назначению комнаты: дерево в жилых, плитка 600 мм на кухне и в санузлах, плитка
800 мм в прихожей и коридоре, терраццо на балконе.

## Проверка

- `tests/test_viewer.py`: у каждого предмета сцены есть модель, напольный декор не
  пересекается с мебелью, у страницы нет внешних зависимостей, кроме Three.js.
- Все 67 моделей собираются в Node с three@0.160.0 без ошибок. Скриншоты в headless Chrome
  сняты на IMG_1660, IMG_1662 и IMG_1663.
