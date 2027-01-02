# DeepONet dla równania Poissona

**Największą poprawę przy wspólnej architekturze dało dokładne wymuszenie warunków brzegowych.** Względny błąd testowy L² zmalał o 64,5% w uczeniu nadzorowanym i o 47,5% w PI. Poprawa wystąpiła dla każdego z trzech ziaren. Obie metody słabo odtwarzały sinusy spoza zakresu treningowego.

Badano −u″ = f na [0, 1] przy u(0) = u(1) = 0. Wyniki pochodzą wyłącznie z profilu `full`. Podano średnią ± odchylenie standardowe z trzech przebiegów (42, 43, 44). Zmieniały się inicjalizacja, tasowanie i w PI kolokacja. Dane były stałe, po 100 funkcji na walidację i test. L² to średnia z błędów względnych pojedynczych funkcji, wyrażona w procentach. Rozrzut w tych kolumnach podano w punktach procentowych.

## [B · Warunki brzegowe](B_brzegi.png) i [05 · Czas](05_czas.png)

W porównaniach metod użyto K = 5, P = 32 i MLP 3 × 64. Poza badaniem liczby danych przyjęto N = 1000. Czas w sekundach obejmuje trening i walidację. Kolumna „Do wyboru” podaje czas do bloku, z którego po zakończeniu treningu zachowano wagi.

| Metoda i brzegi | Test L² [%] | Średni błąd bezwzględny na końcach | Do wyboru [s] | Pełne 4000 kroków [s] |
|---|---:|---:|---:|---:|
| Nadzorowana, standard | 9,16 ± 1,72 | 0,006744 ± 0,001407 | 4,92 ± 0,58 | 5,46 ± 0,02 |
| PI, kara brzegowa | 7,46 ± 0,90 | 0,001997 ± 0,000533 | 67,34 ± 14,11 | 79,49 ± 3,57 |
| Nadzorowana, wymuszone | **3,25 ± 0,12** | 0 | 5,65 ± 1,41 | 6,52 ± 0,26 |
| PI, wymuszone | **3,91 ± 1,09** | 0 | 85,65 ± 11,43 | 98,44 ± 6,38 |

Mnożenie wyniku przez x(1−x) wyzerowało błąd na obu końcach. W PI zastąpiło też karę brzegową. W środku przedziału pozostał błąd. Przy standardowych brzegach PI miało niższą średnią testową, lecz pełny trening trwał **14,6 razy dłużej**. Po wymuszeniu brzegów niższą średnią miało uczenie nadzorowane. W obu porównaniach kolejność metod zależała od ziarna.

**Przy wspólnym limicie 5,439 s** (najkrótszy pełny trening standardowy, przed zaokrągleniem) wzięto ostatni ukończony blok każdego przebiegu. Walidacyjne L² wyniosło **11,46 ± 0,56%** dla uczenia nadzorowanego (3960–4000 kroków) i **20,53 ± 6,31%** dla PI (260–280 kroków). Dla wag wybranych z całego treningu było to odpowiednio 8,74 ± 1,83% i 6,68 ± 0,37%. Wagi wybierano według walidacyjnego MSE lub, w PI, wyłącznie według straty fizycznej. [Tabela wyników](B_brzegi.csv) · [Historia średnich](05_czas.csv)

## [01 · Wymiar P](01_P.png) i [02 · Strojenie](02_architektura.png)

- **K = 5.** Dla P = 2, 4 i 5 walidacyjne L² spadło kolejno z 21,11 ± 0,06% do 7,27 ± 0,02% i **5,44 ± 0,75%**. Minimum wypadło przy P = K. Dalsze zwiększanie P nie pomogło. Dla P = 128 błąd wyniósł 8,83 ± 2,09%.
- **K = 10.** Błąd spadł z 22,66 ± 0,26% przy P = 2 do **9,29 ± 0,49%** przy P = 8. Dla P = 16 wyniósł 10,47 ± 0,84%, a dla P = 128 wzrósł do 12,97 ± 1,10%. Siatka pomija P = 10, więc nie da się ustalić, czy dokładnie tam występuje minimum.

| Uczenie nadzorowane, K = 5 | Walidacja L² [%] | Test L² [%] | Trening [s] | Parametry |
|---|---:|---:|---:|---:|
| Punkt odniesienia, P = 64, 3 × 128 | 7,59 ± 1,92 | 8,06 ± 2,15 | 6,75 ± 0,08 | 89 345 |
| Wybrane na walidacji, P = 5, 5 × 128 | 3,75 ± 0,68 | 4,05 ± 0,81 | 9,86 ± 0,17 | 140 171 |

Po [strojeniu](strojenie.csv) błąd testowy zmalał we wszystkich trzech przebiegach, średnio o **4,02 p.p. (49,8%)**. Jeden trening trwał o 46,2% dłużej. Oba etapy przeszukiwania zajęły łącznie 13 min 19 s mierzonego czasu treningu z walidacją, licząc każdy model raz.

## [03 · Liczba funkcji](03_dane.png)

| N | Nadzorowana, test L² [%] | PI, test L² [%] |
|---:|---:|---:|
| 50 | 16,80 ± 2,83 | 7,00 ± 1,61 |
| 100 | **8,67 ± 1,39** | **4,27 ± 0,03** |
| 250 | 9,24 ± 1,76 | 5,45 ± 0,93 |
| 500 | 9,99 ± 0,26 | 4,94 ± 0,82 |
| 1000 | 9,16 ± 1,72 | 7,46 ± 0,90 |
| 2500 | 8,84 ± 1,49 | 6,09 ± 1,54 |
| 5000 | 8,93 ± 1,44 | 7,08 ± 1,70 |

Obie metody najwięcej zyskały między N = 50 a 100. Dalszy wzrost N nie dawał systematycznej poprawy. PI miało niższe średnie dla wszystkich badanych N przy 4000 krokach. Każdy trening obejmował 200 000 przykładów z powtórzeniami, czyli od 4000 przejść po zbiorze dla N = 50 do 40 dla N = 5000.

## [07 · Amplituda](07_amplituda.png)

Obie metody miały minimum przy α = 1, zgodnie z rozkładem treningowym. Przy zmniejszaniu α do 0,5, 0,25 i 0,1 błąd stopniowo rósł, dochodząc do 15,55 ± 4,94% dla uczenia nadzorowanego i 14,17 ± 4,90% dla PI. Przy α = 2 wzrósł do 12,53 ± 1,55% i 11,30 ± 0,01%. Przy α = 4 przekroczył 28% dla obu metod, a przy α = 8 osiągnął **52,81 ± 0,90% i 56,68 ± 1,62%**.

## [08 · Pojedyncze sinusy](08_mody.png) i [C · Projekcja](C_widmo.png)

| k | Nadzorowana L² [%] | PI L² [%] | Nadzorowana RMSE | PI RMSE |
|---:|---:|---:|---:|---:|
| 5 | 82,30 ± 7,59 | 89,71 ± 3,67 | 0,00235 ± 0,00022 | 0,00256 ± 0,00010 |
| 6 | 1689 ± 323 | 1430 ± 84 | 0,03345 ± 0,00639 | 0,02832 ± 0,00167 |
| 10 | 2711 ± 1047 | 3628 ± 898 | 0,01933 ± 0,00747 | 0,02586 ± 0,00640 |
| 20 | 18 082 ± 12 140 | 31 432 ± 19 281 | 0,03222 ± 0,02163 | 0,05602 ± 0,03436 |

Już ostatni mod treningowy k = 5 był trudny. Dla pierwszego niewidzianego modu k = 6 RMSE wzrósł około 14 razy w uczeniu nadzorowanym i 11 razy w PI. Duże L² wynika więc częściowo z rzeczywistego wzrostu błędu bezwzględnego. Dla dalszych modów dodatkowo maleje amplituda dokładnego rozwiązania 1/(kπ)². Wykres 08 pokazuje zakres min–max, tabela powyżej podaje odchylenia standardowe.

Dla k = 5 dokładny współczynnik projekcji to **0,004053**. Uczenie nadzorowane dało 0,001796 ± 0,000170, a PI 0,004140 ± 0,000510. Mimo trafnej średniej projekcji PI po odjęciu rzutu na wymuszony sinus pozostaje składowa prostopadła o RMS 0,002540 ± 0,000109. To niemal cały RMSE, co wskazuje na domieszkę innych składowych. Przy k = 6 znak projekcji zależał od ziarna w obu metodach. Przy k = 10 obie średnie były ujemne (−0,000745 i −0,000309) mimo dodatniej wartości dokładnej 0,001013. [Projekcje](08_C_mody.csv) opisują odpowiedź na konkretne wymuszenie i nie dowodzą liniowości sieci.

---

**Kontrola wykonania.** Intel Core i5-1334U, 2 wątki CPU, Python 3.13.2, PyTorch 2.11.0+cpu. [Plan](../plan.json) obejmował 168 różnych treningów i 672 000 aktualizacji. Po błędzie zapisu Windows wznowiono trening nr 30 od bloku 10 bez zmiany kodu lub planu. [Log](../../../trening_full.log) kończy się wynikiem OK. Powtórne obliczenia z wag potwierdziły 168 wyników walidacyjnych oraz wyniki 54 modeli przeznaczonych do testu. [Wszystkie treningi](treningi.csv) · [Podsumowanie](podsumowanie.txt)
