import unittest
from naive_bayes import NaiveBayes

class TestNaiveBayes(unittest.TestCase):
    def setUp(self):
        self.model = NaiveBayes()
        self.dane = [
            ("darmowe pieniadze kliknij teraz", "spam"),
            ("wygrales darmowy telefon odbierz teraz", "spam"),
            ("super promocja kliknij w link", "spam"),
            ("spotkanie w biurze o trzeciej", "ok"),
            ("czesc jak tam projekt z pythona", "ok"),
            ("wysylam notatki ze spotkania", "ok"),
        ]
        self.model.trenuj(self.dane)

    def test_zliczanie_danych_po_treningu(self):
        self.assertEqual(self.model.liczba_dokumentow, 6)
        self.assertEqual(self.model.licznik_klas["spam"], 3)
        self.assertEqual(self.model.licznik_klas["ok"], 3)

    def test_klasyfikacja_spam(self):
        wynik = self.model.predykcja("darmowy link kliknij")
        self.assertEqual(wynik, "spam")

    def test_klasyfikacja_ok(self):
        wynik = self.model.predykcja("spotkanie z pythona o trzeciej")
        self.assertEqual(wynik, "ok")

    def test_wielkosc_liter_nie_ma_znaczenia(self):
        wynik = self.model.predykcja("DARMOWE PIENIADZE KLIKNIJ")
        self.assertEqual(wynik, "spam")

    def test_nieznane_slowa_nie_powoduja_bledu(self):
        wynik = self.model.predykcja("abrakadabra kosmos rakieta")
        self.assertIn(wynik, ["spam", "ok"])

    def test_etykiety_liczbowe(self):

        model_liczbowy = NaiveBayes()
        model_liczbowy.trenuj([
            ("rakieta planeta orbita", 0),
            ("mecz gol bramka", 1),
        ])
        self.assertEqual(model_liczbowy.predykcja("orbita planeta"), 0)
        self.assertEqual(model_liczbowy.predykcja("bramka mecz"), 1)


if __name__ == "__main__":
    unittest.main()