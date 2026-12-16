import math
from collections import defaultdict

class NaiveBayes:
    def __init__(self):
        self.licznik_klas = defaultdict(int)
        self.licznik_slow = defaultdict(lambda: defaultdict(int))
        self.slowa_w_klasie = defaultdict(int)
        self.slownik = set()
        self.liczba_dokumentow = 0

    def trenuj(self, dane):
        for tekst, klasa in dane:
            self.liczba_dokumentow += 1
            self.licznik_klas[klasa] += 1
            for slowo in tekst.lower().split():
                self.licznik_slow[klasa][slowo] += 1
                self.slowa_w_klasie[klasa] += 1
                self.slownik.add(slowo)

    def predykcja(self, tekst):
        najlepsza_klasa = None
        najlepszy_wynik = -math.inf
        rozmiar_slownika = len(self.slownik)

        for klasa, ile_w_klasie in self.licznik_klas.items():
            wynik = math.log(ile_w_klasie/self.liczba_dokumentow)

            for slowo in tekst.lower().split():
                wystapienia = self.licznik_slow[klasa][slowo]
                p = (wystapienia + 1) / (self.slowa_w_klasie[klasa] + rozmiar_slownika)
                wynik += math.log(p)

            if wynik > najlepszy_wynik:
                najlepszy_wynik = wynik
                najlepsza_klasa = klasa

        return najlepsza_klasa