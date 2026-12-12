"""A clean checkout must work without experiment data."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import service
import pilot


class DemoAvailability(unittest.TestCase):
    def test_optional_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / 'DriverMVT'
            out = Path(tmp) / 'pilot'
            with patch.object(service, 'DATA', data), patch.object(pilot, 'DATA', data), \
                    patch.object(service, 'OUT', out):
                self.assertEqual(service.available_examples(), [])
                data.mkdir()
                (data / 'catalog.csv').write_text('ID;Driver;Video\n4376;5;sample.mp4\n', encoding='utf8')
                (data / 'sample.mp4').touch()
                self.assertEqual(service.available_examples(), [])
                out.mkdir()
                (out / '4376.json').write_text('[]')
                self.assertEqual(service.available_examples(), ['4376'])
