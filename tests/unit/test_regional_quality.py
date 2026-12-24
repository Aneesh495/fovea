import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from fovea.cli.main import main
from fovea.io.pnm import write_pfm

class RegionalQualityTests(unittest.TestCase):
    def compare(self, width, height, target, predicted, tile):
        with tempfile.TemporaryDirectory() as d:
            old, new = Path(d)/'old.pfm', Path(d)/'new.pfm'
            write_pfm(str(old),width,height,target)
            write_pfm(str(new),width,height,predicted)
            with redirect_stdout(io.StringIO()) as out:
                main(['compare-pfm',str(old),str(new),'--tile-size',str(tile)])
            return json.loads(out.getvalue())

    def test_small_bad_tile_cannot_hide_in_pooled_error(self):
        # One bad 1x1 edge tile, one good 2x1 tile. Independent oracle counts
        # RGB scalar errors and weights each tile equally.
        stats=self.compare(3,1,[0.0]*9,[0.0]*6+[10.0]*3,2)
        self.assertAlmostEqual(stats['pooled_rmse'],10/math.sqrt(3))
        self.assertAlmostEqual(stats['balanced_tile_rmse'],10/math.sqrt(2))
        self.assertEqual(stats['worst_tile'],{'x':2,'y':0,'width':1,'height':1,'rmse':10.0})
        self.assertEqual(stats['tile_count'],2)

    def test_equal_error_control_and_partial_edge_tiles(self):
        stats=self.compare(3,3,[0.0]*27,[2.0]*27,2)
        self.assertEqual(stats['pooled_rmse'],2)
        self.assertEqual(stats['balanced_tile_rmse'],2)
        self.assertEqual(stats['worst_tile']['rmse'],2)
        self.assertEqual(stats['tile_count'],4)

    def test_nonfinite_input_is_rejected(self):
        from fovea.io.quality import regional_rmse
        with self.assertRaisesRegex(ValueError,'finite'):
            regional_rmse(1,1,[0,0,0],[0,float('nan'),0],1)
