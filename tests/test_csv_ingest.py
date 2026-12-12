"""Check that late changes in CSV values survive conversion to Parquet."""
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ingest_one import write_portolan_tabular_parquet  # noqa: E402


class CsvIngestTest(unittest.TestCase):
    def test_late_quoted_comma_and_text_zip(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "records.csv"
            output = source.with_suffix(".parquet")
            with source.open("w", encoding="utf-8") as stream:
                stream.write("id,category,Zip_Code\n")
                # Keep both exceptions beyond the default inference sample.
                for i in range(60000):
                    stream.write(f"{i},ordinary,78212\n")
                stream.write('60000,"one, two",78212\n60001,ordinary,Not Listed\n')

            write_portolan_tabular_parquet(None, str(source), output)
            table = pq.read_table(output)
            self.assertEqual(table.num_rows, 60002)
            self.assertEqual(table["category"][60000].as_py(), "one, two")
            self.assertEqual(table["Zip_Code"][60001].as_py(), "Not Listed")


if __name__ == "__main__":
    unittest.main()
