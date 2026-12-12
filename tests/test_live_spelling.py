import unittest
from unittest.mock import patch

import numpy as np

from app import app_web


class LiveSpellingTests(unittest.TestCase):
    def test_stable_letters_form_text_and_manual_edits_work(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        predictions = (
            [({"A": 1.0}, frame, "mock")] * 15
            + [({"nothing": 1.0}, frame, "mock")] * 5
            + [({"B": 1.0}, frame, "mock")] * 15
        )
        state = None

        with patch.object(app_web, "_clasificar", side_effect=predictions):
            for _ in range(14):
                _, _, text, state, _ = app_web._procesar_deletreo_en_vivo(
                    frame, state, usar_mano=False
                )
            self.assertEqual(text, "")

            _, _, text, state, _ = app_web._procesar_deletreo_en_vivo(
                frame, state, usar_mano=False
            )
            self.assertEqual(text, "A")

            for _ in range(5):
                _, _, text, state, _ = app_web._procesar_deletreo_en_vivo(
                    frame, state, usar_mano=False
                )
            self.assertEqual(text, "A")

            for _ in range(14):
                _, _, text, state, _ = app_web._procesar_deletreo_en_vivo(
                    frame, state, usar_mano=False
                )
            self.assertEqual(text, "A")
            _, _, text, state, _ = app_web._procesar_deletreo_en_vivo(
                frame, state, usar_mano=False
            )
            self.assertEqual(text, "AB")

        text, state, _ = app_web._editar_texto_deletreado(state, "espacio")
        self.assertEqual(text, "AB ")
        text, state, _ = app_web._editar_texto_deletreado(state, "borrar")
        self.assertEqual(text, "AB")
        text, state, _ = app_web._editar_texto_deletreado(state, "limpiar")
        self.assertEqual(text, "")
        self.assertIsNone(state.bloqueada)


if __name__ == "__main__":
    unittest.main()
