import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import project_images


class TestArgParsing(unittest.TestCase):
    def test_defaults(self):
        args = project_images.parse_args(["face.jpg"])
        self.assertEqual(args.input, "face.jpg")
        self.assertEqual(args.method, "crop")
        self.assertEqual(args.num_steps, 1000)
        self.assertFalse(args.no_tiled)
        self.assertFalse(args.video)

    def test_extended_projection_flags(self):
        args = project_images.parse_args(
            ["imgs/", "--no-tiled", "--video", "--video-mode", "2",
             "--num-steps", "500"])
        self.assertTrue(args.no_tiled)
        self.assertTrue(args.video)
        self.assertEqual(args.num_steps, 500)


class TestCenterCrop(unittest.TestCase):
    def setUp(self):
        try:
            import PIL  # noqa: F401
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("Pillow/numpy not installed")

    def test_center_crop_wide_image(self):
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "in.png")
            dst = os.path.join(d, "out.png")
            Image.fromarray(np.zeros((200, 600, 3), dtype=np.uint8)).save(src)

            project_images.center_crop(src, dst, size=1024)

            with Image.open(dst) as out:
                self.assertEqual(out.size, (1024, 1024))

    def test_center_crop_tall_image(self):
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "in.jpg")
            dst = os.path.join(d, "out.png")
            Image.fromarray(np.zeros((800, 300, 3), dtype=np.uint8)).save(src)

            project_images.center_crop(src, dst, size=256)

            with Image.open(dst) as out:
                self.assertEqual(out.size, (256, 256))


class TestPrepareInputs(unittest.TestCase):
    def setUp(self):
        try:
            import PIL  # noqa: F401
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("Pillow/numpy not installed")

    def test_prepare_single_image(self):
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "face.png")
            Image.fromarray(np.zeros((100, 300, 3), dtype=np.uint8)).save(src)
            work_dir = os.path.join(d, "aligned")

            prepared = project_images.prepare_inputs(src, work_dir, size=64)

            self.assertEqual(len(prepared), 1)
            self.assertTrue(os.path.isfile(prepared[0]))
            with Image.open(prepared[0]) as out:
                self.assertEqual(out.size, (64, 64))

    def test_empty_folder_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                project_images.prepare_inputs(d, os.path.join(d, "out"))


if __name__ == "__main__":
    unittest.main()
