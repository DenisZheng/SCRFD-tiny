from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
import torch
import yaml

from nets import nn
from tools.export_wider_preds import _fixed_detections, _fixed_letterbox, main


class FixedWiderExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_letterbox_centers_small_images_and_uses_rounded_axis_scales(self):
        small = np.full((11, 17, 3), (17, 127, 239), dtype=np.uint8)
        padded, scale, pad = _fixed_letterbox(small, 32, no_upscale=True)
        self.assertEqual((padded.shape, scale, pad), ((32, 32, 3), (1., 1.), (7, 10)))
        np.testing.assert_array_equal(padded[10:21, 7:24], small)
        outside = padded.copy()
        outside[10:21, 7:24] = 0
        self.assertFalse(outside.any())

        large = np.zeros((37, 73, 3), dtype=np.uint8)
        _, scale, pad = _fixed_letterbox(large, 32, no_upscale=True)
        self.assertEqual((scale, pad), ((32 / 73, 16 / 37), (0, 8)))

    def test_fixed_nms_clips_first_and_excludes_scores_at_threshold(self):
        boxes = torch.tensor([[2., 2., 13., 17.], [7., 10., 13., 17.], [0., 0., 4., 8.],
                              [18., 18., 22., 20.], [17., 18., 22., 20.]])
        scores = torch.tensor([.9, .8, .97, .02, .5])
        result = _fixed_detections(boxes, scores, (11, 17), (1., 1.), (7, 10), .02, .4)
        # 前两框在输入空间重叠不足，裁到原图后相同；仅保留 0.9。纯补边的框和 0.02 的框被淘汰。
        torch.testing.assert_close(torch.tensor(result), torch.tensor([[0., 0., 6., 7., .9],
                                                                      [10., 8., 15., 10., .5]]))

    def test_cli_exports_local_checkpoint_and_refuses_stale_predictions(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / 'images' / '0--Event' / 'photo.jpg'
            image.parent.mkdir(parents=True)
            self.assertTrue(cv2.imwrite(str(image), np.full((11, 17, 3), 60, dtype=np.uint8)))
            cfg_path = Path(__file__).resolve().parents[1] / 'utils' / 'args.yaml'
            params = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
            weights = root / 'fixture.pt'
            torch.save({'model': nn.version_n(params)}, weights)
            pred = root / 'pred'
            args = ['--ckpt', str(weights), '--device', 'cpu', '--images-root', str(root / 'images'),
                    '--out', str(pred), '--input-size', '32', '--conf-threshold', '1',
                    '--protocol', 'fixed-letterbox', '--no-upscale']

            log = StringIO()
            with redirect_stdout(log):
                main(args)
                with self.assertRaises(FileExistsError):
                    main(args)
            self.assertIn('images=1 upscaled=0 would_upscale=1', log.getvalue())
            self.assertEqual((pred / '0--Event' / 'photo.txt').read_bytes(), b'0--Event/photo.jpg\n0\n')


if __name__ == '__main__':
    unittest.main()
