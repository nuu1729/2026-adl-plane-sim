# CAD 確認結果(build.py が自動生成)

## 1. 干渉(交差体積 > 0.01 mm³ の組)

干渉なし(全 20 部品・市販品の全組み合わせ)

## 2. ゴム通路(ノーズのボス後端 x=4 → ペグ x=208、半径 5.0 mm の円柱。ペグの手前 25 mm はゴムの輪だけなので半径 3.0 mm まで絞る)

ゴム通路に入り込む部品: なし

## 3. すきま(はめあい・回転部)

| 部品 A | 部品 B | 最小すきま mm |
|---|---|---|
| propeller | nose_plug | 0.000 |
| propeller | fuselage_front | 2.429 |
| spinner | propeller | 0.120 |
| spinner | rubber_bar | 0.215 |
| rubber_bar | propeller | 0.000 |
| motor_peg | fuselage_rear | 0.050 |
| motor_peg | hatch | 0.107 |
| h_tail | fuselage_rear | 0.081 |
| h_tail | v_tail | 0.000 |
| wing_center | fuselage_front | 0.060 |
| wing_right | wing_center | 0.000 |
| wing_right | fuselage_front | 1.358 |
| hatch | fuselage_rear | 0.118 |
| nose_plug | fuselage_front | 0.000 |
| fuselage_rear | fuselage_front | 0.000 |
| wing_joiner_right | wing_right | 0.150 |
| wing_joiner_right | wing_center | 0.150 |
| ht_pivot_pin | fuselage_rear | 0.050 |
| ht_pivot_pin | h_tail | 0.147 |

## 3b. 差し込み経路(抜く向きへ 0.25 mm〜差込長さまでずらした途中の最大交差体積。許容 0.2 mm³ = クリック突起)

| 差す部品 | 受け側 | 差込長さ mm | 最大交差体積 mm³ | そのときの抜き量 mm | 判定 |
|---|---|---|---|---|---|
| nose_plug | fuselage_front | 8.0 | 0.000 | 8.00 | OK |
| fuselage_rear | fuselage_front | 9.0 | 0.063 | 3.43 | OK |

## 4. 造形範囲(想定 256.0 x 256.0 x 256.0 mm、Z はサポート 0.0 mm 込み)

| 部品 | 造形時の寸法 X x Y x Z mm | 判定 | 向き |
|---|---|---|---|
| fuselage_front | 36.7 x 27.2 x 140.0 | OK | 機首を下(分割面を上)に立てる。外皮は線 1 本の縦の壁 |
| fuselage_rear | 28.6 x 21.9 x 99.0 | OK | 尾端を下(差込スリーブを上)に立てる。外皮は線 1 本の縦の壁 |
| nose_plug | 24.7 x 24.0 x 16.5 | OK | カウル前面を上、差込部を下。ボスの後端(差込部の内側に浮く)にだけサポート |
| hatch | 12.7 x 8.8 x 27.4 | OK | 後端を下にして立てる(外皮・フランジとも縦の壁になる) |
| wing_center | 9.7 x 18.7 x 64.4 | OK | 前縁を下に立てる(翼弦が縦)。ジョイナーの角穴・ねじ穴は横向き |
| wing_right | 143.5 x 6.3 x 62.1 | OK | 前縁を下に立てる(翼弦が縦、翼板は線 1 本の縦の壁)。前縁の直線部が床に沿うよう翼面内で回してある。ブリム 5 mm |
| wing_left | 143.5 x 6.3 x 62.1 | OK | 同上(左右対称) |
| h_tail | 32.5 x 120.0 x 5.1 | OK | 上面を下にして平置き(平板なので床に密着。キール・補強リブが上に立つ)。積層 0.15 で翼板 3 層 |
| v_tail | 44.4 x 42.6 x 1.4 | OK | 左側面(補強帯のない平らな面)を下にして平置き。積層 0.15 で板 3 層 |
| propeller | 87.2 x 13.5 x 75.5 | OK | プロペラ面を立てる(軸が水平)。1 枚を真下に向け、その翼端と上 2 枚の下側の縁にサポート |
| spinner | 11.2 x 11.2 x 10.2 | OK | 先端を上、スカートを下 |
| rubber_bar | 3.0 x 9.0 x 2.4 | OK | 平らな面を下に寝かせる(押出がバーの長さ方向に並び、曲げに強い) |
| motor_peg | 5.5 x 5.5 x 14.8 | OK | 頭を下にして立てる |
| wing_joiner_right | 21.4 x 3.1 x 3.1 | OK | 寝かせて刷る(押出が長さ方向に並び、曲げに強い)。2 本とも同じ形 |
| wing_joiner_left | 21.4 x 3.1 x 3.1 | OK | 同上 |
| ht_pivot_pin | 3.6 x 3.6 x 6.9 | OK | 頭を下にして立てる |

## 5. FDM の造形性(ノズル 0.4、推奨造形向き)

- 細すぎる壁: 各層(0.2 mm ごと)の断面から、幅 0.40 mm の線で描けない部分の面積の割合
- 下向きの面: 鉛直から 45° より寝ている下向きの面(床の上 0.3 mm より上)。穴の天井(ブリッジ)も含む

| 部品 | 描けない割合 | 下向きの面 mm²(うち 70° 超) | 主な場所 |
|---|---|---|---|
| fuselage_front | 0.0 % | 55(28) |  |
| fuselage_rear | 0.3 % | 97(73) | 差込スリーブの付け根の内側の段(0.4 mm) |
| nose_plug | 0.2 % | 260(249) | ボスの後端と前面板の下(差込部の内側)。サポートが要る |
| hatch | 1.7 % | 20(15) |  |
| wing_center | 0.6 % | 77(64) | ジョイナーの角穴の天井(ブリッジ) |
| wing_right | 0.5 % | 54(49) | ジョイナーの角穴の天井(幅 3.3 のブリッジ)と楕円翼端の前縁。サポート不要〜翼端だけ |
| wing_left | 0.5 % | 54(49) | 同上 |
| h_tail | 0.0 % | 14(11) | ピボット穴の天井(ブリッジ) |
| v_tail | 0.0 % | 0(0) |  |
| propeller | 0.3 % | 376(59) | 羽根の下側の縁。サポートが要る |
| spinner | 0.1 % | 54(21) |  |
| rubber_bar | 0.4 % | 2(0) |  |
| motor_peg | 0.0 % | 0(0) |  |
| wing_joiner_right | 0.2 % | 0(0) |  |
| wing_joiner_left | 0.2 % | 0(0) |  |
| ht_pivot_pin | 0.0 % | 0(0) |  |
