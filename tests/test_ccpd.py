from __future__ import annotations

import unittest

from src.lpr.ccpd import decode_ccpd_plate_name


class CcpdDecodeTest(unittest.TestCase):
    def test_decodes_roboflow_ccpd_name(self) -> None:
        name = (
            "00360785590278-91_265-311-485_406-524-406-524_313-"
            "520_311-485_402-489-0_0_3_24_28_24_31_33-117-16_jpg.rf.demo.jpg"
        )
        self.assertEqual(decode_ccpd_plate_name(name), "皖AD04079")

    def test_rejects_out_of_range_plate_index(self) -> None:
        name = "demo-0-0_0_3_24_28_24_99_33-117-16_jpg.rf.demo.jpg"
        with self.assertRaises(ValueError):
            decode_ccpd_plate_name(name)


if __name__ == "__main__":
    unittest.main()
