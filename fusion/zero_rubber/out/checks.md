# CAD 確認結果(build.py が自動生成)

## 1. 干渉(交差体積 > 0.01 mm³ の組)

干渉なし(全 25 部品・市販品の全組み合わせ)

## 2. ゴム通路(S フック x=16 → ペグ x=208、半径 5.0 mm の円柱。ペグの手前 25 mm はゴムの輪だけなので半径 3.0 mm まで絞る)

ゴム通路に入り込む部品: なし

## 3. すきま(はめあい・回転部)

| 部品 A | 部品 B | 最小すきま mm |
|---|---|---|
| propeller | nose_plug | 0.500 |
| propeller | fuselage_front | 3.000 |
| spinner | propeller | 0.115 |
| h_tail | fuselage_rear | 0.120 |
| h_tail | v_tail | 0.000 |
| wing_center | fuselage_front | 0.060 |
| wing_right | wing_center | 0.000 |
| wing_right | fuselage_front | 1.373 |
| hatch | fuselage_rear | 0.118 |
| nose_plug | fuselage_front | 0.000 |
| fuselage_rear | fuselage_front | 0.000 |

## 4. 造形範囲(想定 153.0 x 77.0 x 165.0 mm、Z はサポート 5.0 mm 込み)

| 部品 | 造形時の寸法 X x Y x Z mm | 判定 | 向き |
|---|---|---|---|
| fuselage_front | 36.7 x 27.2 x 140.0 | OK | 機首を下(分割面を上)に立てる。機首の縁とねじボスの下側にサポート。床から 5 mm 浮かせる |
| fuselage_rear | 28.0 x 21.9 x 99.0 | OK | 尾端を下(差込スリーブを上)に立てる。尾端・ピボット耳の下側にサポート |
| nose_plug | 25.4 x 25.3 x 13.0 | OK | カウル前面を上、差込部を下。差込部の縁にサポート(前面は無傷で残る) |
| hatch | 27.4 x 8.8 x 12.3 | OK | 外皮を下・フランジを上。外皮の外側に細いサポート |
| wing_center | 9.7 x 18.5 x 64.4 | OK | 前縁を下に立てる(翼弦が縦)。ロッド・ピン穴は横向きになるので造形後にドリルでさらう |
| wing_right | 62.4 x 91.6 x 111.8 | OK | 付け根を下・翼端を上に 45° 傾け、下面(リブ側)にサポート。上面は無傷 |
| wing_left | 62.4 x 91.6 x 111.8 | OK | 同上(左右対称) |
| h_tail | 5.1 x 120.0 x 32.4 | OK | 前縁を下に立てる(翼弦が縦)。キール側面にサポート |
| v_tail | 42.6 x 1.4 x 44.4 | OK | 前縁を下に立てる。差込舌は横向きで精度が出る |
| propeller | 95.8 x 13.7 x 82.9 | OK | プロペラ面を立てる(軸が水平)。1 枚を真下に向け、その翼端と上 2 枚の下側の縁にサポート |
| spinner | 9.1 x 9.1 x 9.2 | OK | 先端を上、スカートを下。スカートの縁にサポート(内部の樹脂が抜ける) |
