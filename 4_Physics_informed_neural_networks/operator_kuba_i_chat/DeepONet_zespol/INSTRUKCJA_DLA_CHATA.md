# Zadanie dla lokalnego asystenta z dostępem do terminala

Uruchom w tym folderze kompletny eksperyment DeepONet dla równania Poissona. Wykonaj test techniczny, pełne obliczenia i kontrolę raportu. Po zakończeniu opisz wyniki po polsku. Kod i plan są gotowe. Nie ograniczaj zadania do wygenerowania poleceń.

## 1. Sprawdź środowisko

1. Przejdź do katalogu zawierającego run.py, wykresy.py, sprawdz.py i requirements.txt. Jeżeli jest tylko archiwum DeepONet_zespol.zip, rozpakuj je do osobnego katalogu. Zachowaj istniejące wyniki.
2. Na Windowsie sprawdź dostępne interpretery przez py -0p i lokalne środowiska wirtualne projektu. Użyj Pythona 3.10+ z PyTorch, NumPy i Matplotlib. Preferuj działającą instalację GPU. Ten komputer może mieć GTX 1650 oraz osobny interpreter z PyTorch CUDA. Nie zakładaj, że domyślny python korzysta z tej karty.
3. W PowerShellu ustaw zmienną $pythonExe na pełną ścieżkę wybranego interpretera. Poniżej przykład dla Pythona dostępnego w PATH. Zmień pierwszy wiersz, jeśli właściwy interpreter znajduje się gdzie indziej.

```powershell
$pythonExe = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$env:PYTHONUTF8 = "1"
& $pythonExe -c "import sys, torch, numpy, matplotlib; print(sys.executable, torch.__version__, torch.version.cuda); d='cuda' if torch.cuda.is_available() else 'cpu'; print(torch.cuda.get_device_name(0) if d=='cuda' else 'CPU'); print(torch.ones(3,device=d).sum().item())"
```

Jeżeli brakuje pakietów, doinstaluj brakujące zależności w środowisku projektu. Gdy nie ma odpowiedniego środowiska, utwórz lokalne .venv i użyj jego interpretera. W przypadku karty NVIDIA sprawdź zgodność wydania PyTorch z GPU i sterownikiem. Nie zastępuj działającej instalacji CUDA wersją CPU. Bez dostępnej karty można wykonać całość na CPU. Podaj użytkownikowi wybrany sprzęt. Na Linuxie użyj analogicznych poleceń z właściwym interpreterem.

## 2. Uruchom test techniczny

```powershell
& $pythonExe -u run.py --profile smoke
if ($LASTEXITCODE -ne 0) { throw "Błąd testu technicznego" }
& $pythonExe sprawdz.py --profile smoke
if ($LASTEXITCODE -ne 0) { throw "Niekompletny raport testowy" }
```

Sprawdź, czy powstało osiem wykresów w obu formatach i czy kontrola wypisała OK. Wyników smoke nie wykorzystuj w analizie naukowej. Jeśli test wykryje problem, usuń przyczynę i ponów test. Po powodzeniu od razu przejdź do pełnej serii.

## 3. Przeprowadź pełne obliczenia

```powershell
& $pythonExe -u run.py --profile full 2>&1 | Tee-Object -FilePath trening_full.log -Append
if ($LASTEXITCODE -ne 0) { throw "Przerwano pełny przebieg. Sprawdź log." }
& $pythonExe sprawdz.py --profile full
if ($LASTEXITCODE -ne 0) { throw "Niekompletny raport końcowy" }
```

Uruchom tylko jeden proces treningowy dla tego katalogu. Jest od 165 do 168 różnych treningów po 4000 aktualizacji, zależnie od powtórnego użycia już policzonej architektury. Wybierz sesję terminala, która przetrwa długie obliczenia. Monitoruj log i liczbę plików done.json. Nie zamykaj procesu po pierwszym komunikacie ani po upływie krótkiego limitu narzędzia. Jeżeli sesja nie pozwala czekać do końca, pozostaw proces w działającym terminalu, podaj jego stan i ścieżkę logu. Nie deklaruj zakończenia przed kontrolą wyników.

- Po zatrzymaniu wykonaj ponownie to samo polecenie z tym samym interpreterem i sprzętem. Skrypt pomija ukończone modele, a rozpoczęty trening wznawia od ostatniego zapisu co 10 bloków. Pierwsze 9 bloków może wymagać powtórzenia. Nie zmieniaj kodu ani planu w połowie serii.
- Jeśli plan lub urządzenie zmieniły się świadomie, wybierz nowy katalog, np. --out wyniki_drugie, i przekaż identyczny argument również do sprawdz.py. Nie usuwaj istniejących danych.
- Jeśli chcesz ponownie wygenerować raport z ukończonych treningów, użyj polecenia poniżej. Nie wymaga powtórnego treningu.

```powershell
& $pythonExe run.py --profile full --plots-only
```

## 4. Sprawdź wyniki i przygotuj wnioski

Odczytaj wyniki/full/raport/podsumowanie.txt oraz tabele CSV i obejrzyj wykresy PNG. Pliki PDF służą do prezentacji. Historia każdego treningu, zapis wag i parametry znajdują się w wyniki/full/runs. Zapisz w wyniki/full/raport/WNIOSKI.md krótkie wnioski z rzeczywistymi wartościami i podaj użytkownikowi ścieżkę do raportu. Uwzględnij następujące pytania.

| Wykres | Co sprawdzić |
|---|---|
| 01 | Jak zmienia się błąd walidacyjny z P dla K=5 i K=10? Czy widać zmianę w pobliżu P=K? |
| 02 | Która kombinacja głębokości i szerokości minimalizuje błąd walidacyjny? Porównaj ją z punktem odniesienia na teście z tabeli strojenie.csv. Czy poprawa wystąpiła i ile kosztowała? |
| 03 | Jak obie metody reagują na zmianę N przy tej samej liczbie kroków? |
| 05 | Porównaj czas treningu, błąd po porównywalnym czasie i końcową dokładność wybranych wag. Oddziel czas pełnego treningu od czasu dojścia do wybranych wag. |
| 07 | Przy których amplitudach błąd rośnie? Wartość α=1 odpowiada rozkładowi treningowemu. |
| 08 | Porównaj k=5 i k=6 oraz dalsze mody. Podaj L² i RMSE. Wysokie błędy względne mogą wynikać częściowo z małej amplitudy dokładnego rozwiązania. |
| B | Dla każdej metody porównaj zwykłe i dokładnie wymuszone warunki brzegowe. Rozdziel błędy na końcach od błędu całego rozwiązania. |
| C | Porównaj współczynnik projekcji na wymuszony sinus z 1/(kπ)². Zwróć uwagę na znak i możliwość domieszki innych modów. |

Na koniec wypisz najważniejsze liczby z odchyleniami między inicjalizacjami. Nie wnioskuj o przewadze którejś metody, jeśli dane są niejednoznaczne. Jeśli pozostaje błąd, opisz go wraz z liczbą ukończonych treningów i ostatnim poprawnym zapisem.

## Założenia eksperymentu

- Uczymy operatora rozwiązania −u″(x)=f(x) z u(0)=u(1)=0. Źródła to sumy sinusów o współczynnikach z rozkładu normalnego N(0,1). Sieć dostaje 50 wartości źródła, a wynik oceniamy na 100 punktach.
- Pełny plan używa inicjalizacji 42, 43 i 44 oraz niezmiennych zbiorów danych. Rozrzut odzwierciedla inicjalizację, tasowanie i losową kolokację. Dane treningowe są zagnieżdżone. Zbiory walidacyjny i testowy zawierają po 100 nowych funkcji. Każdy blok ma 20 kroków z batch size 50, łącznie wykonujemy 200 bloków walidacji. Przy zmianie N liczba przejść po zbiorze się zmienia.
- Supervised wybiera wagi według MSE na walidacji. PI wybiera wagi wyłącznie według walidacyjnej straty fizycznej przy stałej kolokacji. Dokładne rozwiązania w PI służą wyłącznie do pomiaru jakości. Czasy obejmują pętlę treningu i walidację, pomijają zapisy na dysk, dodatkową diagnostykę L² oraz testy. Sprzęt i wersja biblioteki są w plan.json.
- Strojenie supervised jest sekwencyjne. Najpierw P z listy 2, 4, 5, 8, 16, 32, 64, 128 przy MLP 3 × 128. Następnie dla wybranego P przy K=5 skan 5 szerokości i 5 głębokości. Wybór według średniego walidacyjnego względnego L². Punkt odniesienia ma P=64 i MLP 3 × 128 przy tym samym K=5. Kod pierwotnego notebooka miał K=10, a opis K=5.
- Wykresy porównawcze 03, 05, 07, 08, B i C stosują wspólną, z góry ustaloną architekturę MLP 3 × 64 oraz P=32, K=5. Dla 03 zmieniamy N od 50 do 5000, w pozostałych N=1000. Obie metody startują z identycznych wag w obrębie ziarna i mają osobne optymalizatory Adam z lr=0,001.
- Standardowy supervised uczy się z dokładnych wartości, standardowy PI ma karę brzegową o wadze 10. W wariancie B obie sieci mnożą wynik przez x(1−x), a PI pomija karę brzegową. Wariant C jest projekcją odpowiedzi, nie dowodem liniowości sieci.
- Liczby w CSV dla względnego L² są ułamkami. Na wykresach i w podsumowaniu są procentami. Wykres 08 pokazuje minimum i maksimum między inicjalizacjami. Tabela zawiera również odchylenia standardowe.
